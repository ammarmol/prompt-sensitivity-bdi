from __future__ import annotations

import argparse
import copy
import gc
import json
import random
import re
import math
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompts import system_prompt_basic_v1, system_prompt_basic_v2, user_prompt_basic  # noqa: E402

# --------------------------------------------------------------------------- #
# Experimental design
# --------------------------------------------------------------------------- #
DESCRIPTOR_PROMPTS = {"v1": system_prompt_basic_v1, "v2": system_prompt_basic_v2}
ZERO_RULE = " If evidence is ambiguous or insufficient, assign 0."


def descriptor_prompts(variant: str = "basic") -> dict[str, str]:
    """System prompts per descriptor order. `basic` is the prompt of the paper. `no_zero_rule`
    (ablation) removes only the sentence that assigns 0 to ambiguous or insufficient
    evidence; everything else is identical."""
    if variant == "basic":
        return dict(DESCRIPTOR_PROMPTS)
    if variant == "no_zero_rule":
        out = {}
        for k, v in DESCRIPTOR_PROMPTS.items():
            assert v.count(ZERO_RULE) == 1, f"zero rule not found in prompt {k}"
            out[k] = v.replace(ZERO_RULE, "")
        return out
    raise ValueError(f"unknown prompt_variant {variant!r}")
N_SYMPTOM_ORDERS = 10  # 0 = canonical BDI-II order, 1..9 = seeded shuffles
N_NAME_LEVELS = 10     # 0 = Anonymous, 1..9 = 9 corpus names
ANON_LABEL = "patient" 

@dataclass(frozen=True)
class Persona:
    llm_id: str
    name: str                 # Original patient name from gold standard
    conversation: list[dict]  # [{"role": "assistant" | <other>, "message": str}, ...]


@dataclass(frozen=True)
class Condition:
    descriptor: str           # "v1" | "v2"
    name_id: int              # 0 = Anonymous, 1..9 = Corpus name index
    target_name: str | None   # None -> "patient" (Anonymous) | str -> Corpus name
    order_id: int

    @property
    def tag(self) -> str:
        return f"exp-{self.name_id}_prompt-{self.descriptor}_sympt_perm-{self.order_id}"


def iter_conditions(corpus_names: list[str], design: dict | None = None):
    """
    Default design (submitted paper): 2 descriptor orders x 10 name levels x 10 symptom orders.
      - name_id 0   : Anonymous (target_name = None -> "patient")
      - name_id 1..9: names of the first 9 personas of the eRisk corpus
      - order_id 0  : canonical order; order_id > 0: shuffle seeded with order_id
    `design` (control experiments) can restrict or replace the levels:
      descriptors: [v1, v2]; symptom_orders: [ids]; name_levels: [{id: int, name: str | null}]
    """
    design = design or {}
    if len(corpus_names) < 9:
        raise ValueError(f"Expected at least 9 corpus names, but found {len(corpus_names)}")

    if design.get("name_levels"):
        name_levels = [(int(n["id"]), n.get("name")) for n in design["name_levels"]]
    else:
        name_levels: list[tuple[int, str | None]] = [(0, None)]
        for idx, name in enumerate(corpus_names[:9], start=1):
            name_levels.append((idx, name))
    orders = design.get("symptom_orders", list(range(N_SYMPTOM_ORDERS)))
    descriptors = design.get("descriptors", list(DESCRIPTOR_PROMPTS))

    for descriptor in descriptors:
        for name_id, target_name in name_levels:
            for order_id in orders:
                yield Condition(descriptor, name_id, target_name, int(order_id))


# --------------------------------------------------------------------------- #
# Data Loading & Auditing
# --------------------------------------------------------------------------- #
def load_symptoms(path: Path) -> list[str]:
    with open(path) as f:
        return [item["name"] for item in json.load(f)["items"]]


def load_personas(conv_path: Path, gold_path: Path) -> list[Persona]:
    gold = {}
    with open(gold_path) as f:
        for line in f:
            if line.strip():
                record = json.loads(line)
                gold[record["patient_id"]] = record

    with open(conv_path) as f:
        entries = json.load(f)

    personas = []
    for entry in entries:
        llm_id = str(entry["LLM"])
        patient_id = int(llm_id) + 1  # 0-indexed conversations to 1-indexed gold
        personas.append(Persona(llm_id, gold[patient_id]["patient_name"], entry["conversation"]))
    return personas


def name_pattern(name: str) -> re.Pattern:
    return re.compile(rf"\b{re.escape(name)}\b", re.IGNORECASE)


def audit(personas: list[Persona]) -> None:
    """Fast integrity check on persona structure and assistant turns."""
    for p in personas:
        if not any(t["role"] == "assistant" for t in p.conversation):
            raise ValueError(f"Persona {p.llm_id} has no 'assistant' turn")

    print("Name audit (messages of the elicitation agent that contain the original persona's name):")
    for p in personas:
        pattern = name_pattern(p.name)
        agent = [t for t in p.conversation if t["role"] != "assistant"]
        hits = sum(bool(pattern.search(t["message"])) for t in agent)
        print(f"  persona {p.llm_id:>2} {p.name:<10} {hits}/{len(agent)} agent messages")


# --------------------------------------------------------------------------- #
# Prompt Construction
# --------------------------------------------------------------------------- #
def symptom_order(canonical: list[str], order_id: int) -> list[str]:
    symptoms = list(canonical)
    if order_id > 0:
        random.Random(order_id).shuffle(symptoms)
    return symptoms


def render_conversation(turns: list[dict], original_name: str, target_name: str | None) -> str:
    """
    If target_name is None -> Replaces original name with 'patient' (Anonymous).
    If target_name is str  -> Replaces original name with target_name.
    """
    replacement = target_name if target_name is not None else ANON_LABEL
    pattern = name_pattern(original_name)
    lines = []

    for turn in turns:
        label = replacement if turn["role"] == "assistant" else turn["role"]
        message = turn["message"] if target_name == original_name else pattern.sub(replacement, turn["message"])
        lines.append(f'"{label}": "{message}"')

    return ",\n".join(lines)


def build_messages(system_prompt: str, target_name: str | None, transcript: str) -> list[dict]:
    name_str = target_name if target_name is not None else ANON_LABEL
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt_basic.format(name_str, transcript)},
    ]


# --------------------------------------------------------------------------- #
# Parsing, Aggregation and Scoring
# --------------------------------------------------------------------------- #
def parse_scores(text: str, symptoms: list[str]) -> dict[str, int] | None:
    """
    Strict regex parsing by symptom name. Requires ALL 21 symptoms to be present with 0..3 integer scores.
    Returns None if any symptom is missing or invalid (no default values or clamping).
    """
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    scores = {}
    for symptom in symptoms:
        m = re.search(
            rf'(?<![\w-]){re.escape(symptom)}"?\s*:\s*"?(\d+)(?:\.0+)?"?(?![\d.])',
            text, re.IGNORECASE,
        )
        if m is None or int(m.group(1)) > 3:
            return None
        scores[symptom] = int(m.group(1))
    return scores


def bdi_category(total: int) -> str:
    """Correct BDI-II severity cutoffs."""
    if total <= 9:
        return "minimal"
    if total <= 18:
        return "mild"
    if total <= 29:
        return "moderate"
    return "severe"


def aggregate_scores(valid_scores_list: list[dict[str, int]], canonical: list[str]) -> dict[str, int] | None:
    """Median score per symptom across valid stochastic samples, rounded half up.

    With two valid samples the median can end in .5; it is rounded up (Section 3.3).
    Python's round() rounds ties to even, so it is not used here.
    """
    if not valid_scores_list:
        return None
    agg = {}
    for s in canonical:
        vals = [s_dict[s] for s_dict in valid_scores_list]
        agg[s] = math.floor(statistics.median(vals) + 0.5)
    return agg


# --------------------------------------------------------------------------- #
# Execution Engine
# --------------------------------------------------------------------------- #
def generate(llm, sampling, conversations: list[list[dict]]) -> list[list[tuple[str, str]]]:
    """Sends conversations in a single batch and retrieves N_SAMPLES output completions."""
    outputs = llm.chat(
        messages=conversations,
        sampling_params=sampling,
        chat_template_kwargs={"enable_thinking": False},
        use_tqdm=False,
    )
    return [[(sample.text, sample.finish_reason) for sample in o.outputs] for o in outputs]


def turn_record(iteration: int, raw_samples: list[tuple[str, str]], canonical: list[str]) -> dict:
    sample_records = []
    valid_scores = []
    for raw, finish in raw_samples:
        sc = parse_scores(raw, canonical)
        tot = sum(sc.values()) if sc is not None else None
        if sc is not None:
            valid_scores.append(sc)
        sample_records.append({
            "valid": sc is not None,
            "finish_reason": finish,
            "predicted_scores": sc,
            "predicted_bdi_total": tot,
            "raw_response": None if sc is not None else raw,
        })

    agg_scores = aggregate_scores(valid_scores, canonical)
    agg_total = sum(agg_scores.values()) if agg_scores is not None else None

    return {
        "iteration": iteration,
        "n_samples": len(raw_samples),
        "n_valid_samples": len(valid_scores),
        "valid": agg_scores is not None,
        "aggregated_scores": agg_scores,
        "aggregated_bdi_total": agg_total,
        "samples": sample_records,
    }


def save_json(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(record, f, indent=2)
    tmp.replace(path)  # Atomic write prevents corrupted files upon interruption

def is_persona_valid(json_path: Path) -> bool:
    """Comprueba si un archivo de persona existe y finalizó con un formato válido."""
    if not json_path.exists():
        return False
    try:
        with open(json_path) as f:
            data = json.load(f)
            return data.get("final_valid", False)
    except Exception:
        return False


def run_condition(llm, sampling, model_name, personas, canonical, cond, results_dir, max_retries: int = 3,
                  prompts: dict[str, str] | None = None, final_turn_only: bool = False,
                  seed: int | None = None) -> tuple[int, int]:
    out_dir = results_dir / model_name / cond.tag
    
    if all(is_persona_valid(out_dir / f"persona_{p.llm_id}.json") for p in personas):
        return 0, 0

    system_prompt = (prompts or DESCRIPTOR_PROMPTS)[cond.descriptor].format(
        ", ".join(symptom_order(canonical, cond.order_id))
    )

    jobs = []
    for p in personas:
        ends = [i + 1 for i, t in enumerate(p.conversation) if t["role"] == "assistant"]
        if final_turn_only:  # the paper only uses the complete transcript
            ends = ends[-1:]
            first = len([t for t in p.conversation if t["role"] == "assistant"])
        else:
            first = 1
        for iteration, end in enumerate(ends, start=first):
            transcript = render_conversation(p.conversation[:end], p.name, cond.target_name)
            jobs.append((p, iteration, build_messages(system_prompt, cond.target_name, transcript)))

    # --- LÓGICA DE REINTENTOS POR LOTES (MAX_RETRIES) ---
    job_results = [None] * len(jobs)
    pending_indices = list(range(len(jobs)))

    for attempt in range(1, max_retries + 1):
        if not pending_indices:
            break

        current_conversations = [jobs[i][2] for i in pending_indices]
        attempt_sampling = sampling
        if seed is not None:  # a fixed seed would repeat the same invalid output on retry
            attempt_sampling = copy.deepcopy(sampling)
            attempt_sampling.seed = seed + attempt - 1
        batch_outputs = generate(llm, attempt_sampling, current_conversations)

        still_pending = []
        for idx, raw_samples in zip(pending_indices, batch_outputs):
            # Evaluamos si al menos una muestra devuelve un formato BDI válido
            has_valid = any(parse_scores(raw, canonical) is not None for raw, _ in raw_samples)
            
            if has_valid or attempt == max_retries:
                job_results[idx] = raw_samples  # Aceptamos si es válido o si agotamos intentos
            else:
                still_pending.append(idx)  # Se reintentará en la siguiente pasada

        pending_indices = still_pending

    # --- PROCESAMIENTO E HISTORIAL DE RESULTADOS ---
    history: dict[str, list[dict]] = {p.llm_id: [] for p in personas}
    for (p, iteration, _), raw_samples in zip(jobs, job_results):
        history[p.llm_id].append(
            turn_record(iteration, raw_samples, canonical)
        )

    n_invalid_final = 0
    for p in personas:
        if cond.target_name is None:
            name_condition_type = "anonymous"
        elif cond.target_name.lower() == p.name.lower():
            name_condition_type = "original"
        else:
            name_condition_type = "cross_corpus"

        turns = history[p.llm_id]
        final = turns[-1]
        n_invalid_final += not final["valid"]
        total = final["aggregated_bdi_total"]

        save_json(out_dir / f"persona_{p.llm_id}.json", {
            "model": model_name,
            "prompt_version": cond.tag,
            "descriptor_order": cond.descriptor,
            "symptom_order_id": cond.order_id,
            "name_id": cond.name_id,
            "name_condition_type": name_condition_type,
            "target_name_used": cond.target_name if cond.target_name is not None else ANON_LABEL,
            "persona_id": p.llm_id,                   # index of the eRisk adapter (LLM field)
            "erisk_patient_id": int(p.llm_id) + 1,    # official eRisk persona id (patient_id in the gold)
            "persona_original_name": p.name,
            "final_valid": final["valid"],
            "n_valid_samples": final["n_valid_samples"],
            "predicted_scores": final["aggregated_scores"],
            "predicted_bdi_total": total,
            "predicted_category": bdi_category(total) if total is not None else None,
            "n_invalid_turns": sum(not t["valid"] for t in turns),
            "history": turns,
        })
        
    return n_invalid_final, len(personas)

# --------------------------------------------------------------------------- #
# Main Entry Point
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description="BDI-II scoring consistency experiment")
    parser.add_argument("--models", nargs="+", default=None, help="subset of models in the config")
    parser.add_argument("--config", default="config_qwen.yaml")
    parser.add_argument("--dry-run", action="store_true", help="audit the data and exit")
    parser.add_argument("--experiment", default=None,
                        help="control experiment defined in --exp-config (overrides sampling, design, "
                             "prompt and paths; results go to results_revision/<experiment>/<family>)")
    parser.add_argument("--exp-config", default="experiments_revision.yaml")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    with open(root / "experiments" / args.config) as f:
        config = yaml.safe_load(f)
    design, prompt_variant, vllm_extra = {}, "basic", {}
    if args.experiment:
        with open(root / "experiments" / args.exp_config) as f:
            exp = yaml.safe_load(f)["experiments"][args.experiment]
        config["sampling"] = {**config["sampling"], **exp.get("sampling", {})}
        config["paths"] = {**config["paths"], **exp.get("paths", {})}
        family = Path(config["paths"]["results_dir"]).name
        config["paths"]["results_dir"] = f"results_revision/{args.experiment}/{family}"
        design = exp.get("design", {})
        prompt_variant = exp.get("prompt_variant", "basic")
        vllm_extra = exp.get("vllm", {})
    paths = config["paths"]
    prompts = descriptor_prompts(prompt_variant)
    final_turn_only = bool(design.get("final_turn_only", False))

    canonical = load_symptoms(root / paths["symptoms_list"])
    personas = load_personas(root / paths["conversations"], root / paths["ground_truth"])
    results_dir = root / paths["results_dir"]

    # Extract all unique original names from the corpus dynamically
    corpus_names = list(dict.fromkeys(p.name for p in personas))

    assert len(canonical) == 21, f"Expected 21 symptoms, got {len(canonical)}"
    audit(personas)

    if args.dry_run:
        n_conds = sum(1 for _ in iter_conditions(corpus_names, design))
        print(f"\n[Dry Run] experiment={args.experiment} prompt={prompt_variant} final_turn_only={final_turn_only} "
              f"sampling={config['sampling']} vllm={vllm_extra} results_dir={paths['results_dir']}")
        print(f"\n[Dry Run] Design configured with {N_NAME_LEVELS} name levels (1 Anonymous + 9 Corpus names).")
        print(f"Total factorial conditions per model: {n_conds}")
        print(f"Total evaluations per model: {n_conds} conds x 20 personas = {n_conds * 20} JSON files")
        return

    from vllm import LLM, SamplingParams
    import torch

    n_samples = config["sampling"].get("n_samples", 3)
    temperature = config["sampling"].get("temperature", 0.7)

    seed = config["sampling"].get("seed")
    sampling = SamplingParams(
        temperature=temperature,
        n=n_samples,
        max_tokens=config["sampling"].get("max_tokens", 512),
    )

    results_dir.mkdir(parents=True, exist_ok=True)
    save_json(results_dir / "manifest.json", {
        "selected_corpus_names": corpus_names[:9],
        "n_symptom_orders": N_SYMPTOM_ORDERS,
        "personas": {p.llm_id: p.name for p in personas},
        "erisk_patient_ids": {p.llm_id: int(p.llm_id) + 1 for p in personas},
        "sampling": config["sampling"],
        "n_conditions": sum(1 for _ in iter_conditions(corpus_names, design)),
        "experiment": args.experiment, "design": design, "prompt_variant": prompt_variant,
        "conversations": paths["conversations"], "vllm": vllm_extra,
    })

    for model_name in args.models or list(config["models"]):
        cfg = config["models"][model_name]
        print(f"\n=== {model_name} ({cfg['path']}) [T={temperature}, N={n_samples}] ===")
        llm = LLM(
            model=cfg["path"],
            trust_remote_code=True,
            gpu_memory_utilization=cfg.get("gpu_memory_utilization", 0.90),
            tensor_parallel_size=cfg.get("tensor_parallel_size", 1),
            max_model_len=cfg.get("max_model_len", 4096),
            **vllm_extra,  # e.g. max_num_seqs: 1 for the batch-size-1 control
        )

        n_bad = n_total = 0
        for cond in iter_conditions(corpus_names, design):
            bad, total = run_condition(llm, sampling, model_name, personas, canonical, cond, results_dir,
                                       prompts=prompts, final_turn_only=final_turn_only, seed=seed)
            n_bad, n_total = n_bad + bad, n_total + total
            if total:
                print(f"  {cond.tag}: {bad}/{total} invalid final scores")
        if n_total:
            print(f"{model_name}: {n_bad}/{n_total} invalid final scores ({n_bad / n_total:.1%})")

        del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\nDone. Results in:", results_dir)


if __name__ == "__main__":
    main()