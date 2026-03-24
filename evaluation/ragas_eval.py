# evaluation/ragas_eval.py
"""
RAGAS evaluation for Dave-GPT (v0.4+ API).

This module wraps RAGAS to evaluate individual Q&A pairs from the
Streamlit chat interface using the modern SingleTurnSample /
EvaluationDataset API.

SETUP OPTIONS:

Option A — Using Ollama (RECOMMENDED for better eval quality):
    1. Install Ollama: https://ollama.com
    2. Pull a model: ollama pull llama3.2
    3. Ollama runs as a background service on http://localhost:11434
    4. Set USE_OLLAMA = True below

Option B — Using HuggingFace (no extra install, but smaller model = less reliable eval):
    1. Set USE_OLLAMA = False below
    2. Uses a lightweight HuggingFace model (TinyLlama) as the judge LLM
    3. Wrapped via LangchainLLMWrapper for RAGAS compatibility

Option C — Non-LLM metrics only (no judge LLM needed):
    1. Set LLM_METRICS = False below
    2. Only runs string-similarity metrics (BLEU, ROUGE) when ground_truth is provided
    3. Less informative but zero extra dependencies
"""

from pathlib import Path

# ── Configuration ──
USE_OLLAMA = True        # Set True if you have Ollama installed
OLLAMA_MODEL = "llama3.2" # Which Ollama model to use as judge
LLM_METRICS = True        # Set False to skip LLM-based metrics entirely
EVALS_DIR = Path(__file__).parent.parent / "evals"


def _get_evaluator_llm():
    """
    Get the LLM wrapper that RAGAS will use as its "judge".

    Ollama path uses llm_factory() with the OpenAI-compatible endpoint.
    HuggingFace path wraps TinyLlama via LangchainLLMWrapper.
    """
    if USE_OLLAMA:
        # Use LangchainLLMWrapper with ChatOllama — this reliably works with RAGAS.
        # llm_factory(..., client=...) does NOT forward the custom client correctly.
        try:
            from langchain_ollama import ChatOllama
        except ImportError:
            from langchain_community.chat_models import ChatOllama
        from ragas.llms import LangchainLLMWrapper
        return LangchainLLMWrapper(ChatOllama(model=OLLAMA_MODEL, timeout=120))
    else:
        try:
            from ragas.llms import LangchainLLMWrapper
        except ImportError:
            # ragas 0.4.x moved LangchainLLMWrapper to integrations
            from ragas.integrations.langchain import LangchainLLMWrapper
        from langchain_community.llms import HuggingFacePipeline
        from transformers import pipeline, AutoModelForCausalLM, AutoTokenizer
        import torch

        model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float32,
            device_map="cpu",
            low_cpu_mem_usage=True,
        )
        pipe = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=256,
            temperature=0.1,
        )
        return LangchainLLMWrapper(HuggingFacePipeline(pipeline=pipe))


def _get_evaluator_embeddings():
    """
    Get the embeddings model for RAGAS.
    Uses the Ragas-native HuggingfaceEmbeddings wrapper around all-MiniLM-L6-v2.
    """
    try:
        from ragas.embeddings import HuggingfaceEmbeddings
        return HuggingfaceEmbeddings(model_name="all-MiniLM-L6-v2")
    except (ImportError, TypeError):
        # Fallback: wrap the LangChain embeddings
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from langchain_community.embeddings import HuggingFaceEmbeddings
        return LangchainEmbeddingsWrapper(
            HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        )


def _normalize_contexts(contexts) -> list[str]:
    """Coerce contexts into a clean list of strings for RAGAS."""
    if contexts is None:
        return []

    if isinstance(contexts, str):
        parts = [part.strip() for part in contexts.split("\n---\n") if part.strip()]
        return parts or [contexts]

    normalized = []
    for item in contexts:
        if item is None:
            continue
        if isinstance(item, str):
            normalized.extend(
                [part.strip() for part in item.split("\n---\n") if part.strip()] or [item]
            )
        else:
            normalized.append(str(item))
    return normalized


def _get_metrics(has_reference: bool = False):
    """
    Return the list of metric instances based on configuration.

    LLM-based metrics (Faithfulness, ResponseRelevancy, ContextPrecision)
    require a judge LLM.  Non-LLM metrics (BLEU, ROUGE) only run when
    a ground-truth reference is available.
    """
    metrics = []

    if LLM_METRICS:
        try:
            from ragas.metrics import Faithfulness, ResponseRelevancy, ContextPrecision
            metrics.extend([Faithfulness(), ResponseRelevancy(), ContextPrecision()])
        except ImportError:
            try:
                # ragas 0.4.x uses AnswerRelevancy instead of ResponseRelevancy
                from ragas.metrics import Faithfulness, AnswerRelevancy, ContextPrecision
                metrics.extend([Faithfulness(), AnswerRelevancy(), ContextPrecision()])
            except ImportError:
                # Fallback to legacy module-level instances
                from ragas.metrics import faithfulness, answer_relevancy, context_precision
                return [faithfulness, answer_relevancy, context_precision]

    if has_reference:
        try:
            from ragas.metrics import BleuScore, RougeScore
            metrics.extend([BleuScore(), RougeScore()])
        except ImportError:
            pass  # Non-LLM metrics not available in this ragas version

    return metrics


def _extract_scores(result, exclude_cols=None):
    """Extract numeric scores from an EvaluationResult."""
    if exclude_cols is None:
        exclude_cols = {"user_input", "response", "retrieved_contexts", "reference"}
    df = result.to_pandas()
    scores = {}
    for col in df.columns:
        if col not in exclude_cols:
            val = df[col].iloc[0] if len(df) == 1 else df[col].mean()
            if isinstance(val, (int, float)):
                scores[col] = round(float(val), 3)
    return scores


def evaluate_single(question: str, answer: str, contexts: list[str],
                     ground_truth: str = None) -> dict:
    """
    Evaluate a single Q&A pair using RAGAS metrics.

    This is called from the Streamlit UI after each answer is generated.
    It returns a dict of metric_name -> score (0.0 to 1.0).

    Args:
        question:     The user's question
        answer:       Dave-GPT's generated answer
        contexts:     List of retrieved context strings
        ground_truth: Optional ground-truth answer for comparison

    Returns:
        Dict like {"faithfulness": 0.85, "response_relevancy": 0.91, ...}
    """
    from ragas import SingleTurnSample, EvaluationDataset, evaluate

    sample = SingleTurnSample(
        user_input=question,
        response=answer,
        retrieved_contexts=_normalize_contexts(contexts),
        reference=ground_truth or "",
    )
    dataset = EvaluationDataset(samples=[sample])

    metrics = _get_metrics(has_reference=bool(ground_truth))
    if not metrics:
        return {"note": "No metrics configured. Set LLM_METRICS=True or install Ollama."}

    kwargs = {"dataset": dataset, "metrics": metrics, "raise_exceptions": True}

    if LLM_METRICS:
        kwargs["llm"] = _get_evaluator_llm()
    kwargs["embeddings"] = _get_evaluator_embeddings()

    # nest_asyncio allows RAGAS's internal asyncio.run() to work inside
    # Streamlit, which already runs its own event loop.
    try:
        import nest_asyncio
        nest_asyncio.apply()
    except ImportError:
        pass

    result = evaluate(**kwargs)
    return _extract_scores(result)


def evaluate_batch(qa_pairs: list[dict]) -> dict:
    """
    Evaluate multiple Q&A pairs at once (e.g., from chat history).

    Args:
        qa_pairs: List of dicts with keys: question, answer, contexts

    Returns:
        Dict of aggregated metric scores (averages)

    Usage:
        pairs = [
            {"question": "What is BNN?", "answer": "...", "contexts": [...]},
            {"question": "What is FAISS?", "answer": "...", "contexts": [...]},
        ]
        scores = evaluate_batch(pairs)
        # {"faithfulness": 0.82, "response_relevancy": 0.88}
    """
    from ragas import SingleTurnSample, EvaluationDataset, evaluate

    samples = [
        SingleTurnSample(
            user_input=p["question"],
            response=p["answer"],
            retrieved_contexts=_normalize_contexts(p.get("contexts", [])),
            reference=p.get("ground_truth", ""),
        )
        for p in qa_pairs
    ]
    dataset = EvaluationDataset(samples=samples)

    has_reference = any(bool(p.get("ground_truth")) for p in qa_pairs)
    metrics = _get_metrics(has_reference=has_reference)
    if not metrics:
        return {"note": "No metrics configured."}

    kwargs = {"dataset": dataset, "metrics": metrics, "raise_exceptions": False}
    if LLM_METRICS:
        kwargs["llm"] = _get_evaluator_llm()
    kwargs["embeddings"] = _get_evaluator_embeddings()

    try:
        import nest_asyncio
        nest_asyncio.apply()
    except ImportError:
        pass

    result = evaluate(**kwargs)

    # Return aggregated means
    exclude_cols = {"user_input", "response", "retrieved_contexts", "reference"}
    df = result.to_pandas()
    scores = {}
    for col in df.columns:
        if col not in exclude_cols:
            val = df[col].mean()
            if isinstance(val, (int, float)):
                scores[col] = round(float(val), 3)
    return scores


def save_results(result_df, experiment_name: str = None):
    """
    Save evaluation results to evals/experiments/ as CSV.

    Args:
        result_df: pandas DataFrame of scores
        experiment_name: Optional name; defaults to timestamp

    Returns:
        Path to the saved CSV file
    """
    import datetime

    experiments_dir = EVALS_DIR / "experiments"
    experiments_dir.mkdir(parents=True, exist_ok=True)

    name = experiment_name or datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = experiments_dir / f"{name}.csv"
    result_df.to_csv(path, index=False)
    return path
