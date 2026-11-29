"""Launch the Week 4 refund agent and its Gradio trace inspector."""

import argparse
import json
import os
import re
from html import escape
from pathlib import Path

import gradio as gr
from dotenv import load_dotenv

from refund_agent.agent import SCENARIOS, run_agent
from refund_agent.ollama_model import OllamaModel
from refund_agent.openai_model import OpenAIModel


ROOT = Path(__file__).resolve().parent
SCENARIOS_BY_ORDER = {str(scenario.order_id): name for name, scenario in SCENARIOS.items()}
ORDER_NUMBER = re.compile(r"(?<!\w)(\d+)(?!\w)")
MODELS = {"ollama": OllamaModel, "openai": OpenAIModel}
COLUMNS = (("Baseline", "baseline"), ("Retry x3 (mine)", "retry3"), ("Fixed", "fixed"))
EMPTY_COLUMNS = ("", "", None) * len(COLUMNS)


def scenario_for_question(question):
    order_numbers = ORDER_NUMBER.findall(question or "")
    if len(order_numbers) != 1 or order_numbers[0] not in SCENARIOS_BY_ORDER:
        raise ValueError("Enter one sample order number, or choose an example below.")
    return SCENARIOS_BY_ORDER[order_numbers[0]]


def describe(run):
    evaluation = "Pass" if run["evaluation"]["passed"] else "Fail"
    proposal = run["model_recommendation"] or "None"
    return (
        f"**Model:** {run['model']}  ·  **Execution:** {run['execution_status']}\n\n"
        f"**Task outcome:** {run['task_outcome']}\n\n"
        f"**Model proposal:** {proposal}  ·  **Recommendation:** {run['recommendation']}\n\n"
        f"**Expected:** {run['evaluation']['expected']}  ·  **Evaluation:** {evaluation}\n\n"
        f"**Stop reason:** {run['stop_reason'].replace('_', ' ')}\n\n"
        f"**Policy version:** {run['policy_version'] or 'not retrieved'}  ·  "
        f"**Policy attempts:** {run['policy_attempts']}  ·  **Retries:** {run['retry_count']}"
    )


def trace_details(run):
    rows = []
    depths = {}
    for span in run["spans"]:
        depth = depths.get(span["parent_id"], -1) + 1
        depths[span["id"]] = depth
        label = (
            f"{'↳ ' * depth}{span['name']} · {span['status']} · "
            f"{span['start_ms']} ms start · {span['duration_ms']} ms duration"
        )
        details = escape(json.dumps(span["attributes"], indent=2))
        rows.append(f"<details><summary>{escape(label)}</summary><pre>{details}</pre></details>")
    return "".join(rows)


def compare_runs(question, model_mode="ollama"):
    try:
        scenario = scenario_for_question(question)
    except ValueError as error:
        return (str(error), *EMPTY_COLUMNS)

    model_class = MODELS.get(model_mode)
    if model_class is None:
        return ("Choose a model mode.", *EMPTY_COLUMNS)
    if model_mode == "openai" and not os.getenv("OPENAI_API_KEY", "").strip():
        return ("Set OPENAI_API_KEY in the local .env and restart the app.", *EMPTY_COLUMNS)

    order_id = SCENARIOS[scenario].order_id
    runs = [run_agent(scenario, profile, model_class(order_id)) for _, profile in COLUMNS]
    heading = f"Order #{order_id} · {scenario.replace('-', ' ').capitalize()}"
    if runs[0]["stop_reason"] in ("ollama_unavailable", "ollama_model_missing"):
        heading += " — start Ollama and check that the configured model is installed."
    return (heading, *(item for run in runs for item in (describe(run), trace_details(run), run)))


def create_app():
    with gr.Blocks(title="Refund Agent Workshop", analytics_enabled=False) as demo:
        gr.Markdown("# Refund Agent Workshop")
        with gr.Row():
            question = gr.Textbox(
                value="Can I get a refund for order 105?",
                label="Refund request",
                placeholder="Enter a question about a sample order",
                scale=4,
            )
            compare = gr.Button("Compare runs", variant="primary", scale=1)
        examples = gr.Dropdown(
            choices=[
                (
                    f"Order #{case.order_id} · {name.replace('-', ' ').capitalize()}",
                    f"Can I get a refund for order {case.order_id}?",
                )
                for name, case in SCENARIOS.items()
            ],
            label="Sample requests",
            elem_id="sample-requests",
            value=None,
            interactive=True,
        )
        examples.input(lambda sample: sample or "", examples, question, api_visibility="private")
        model_mode = gr.Dropdown(
            choices=[
                ("Ollama · local Qwen tool calls", "ollama"),
                ("OpenAI · live tool calls", "openai"),
            ],
            value="ollama",
            label="Model",
            interactive=True,
        )
        result = gr.Markdown()
        outputs = [result]
        with gr.Row():
            for title, _ in COLUMNS:
                with gr.Column(min_width=360):
                    gr.Markdown(f"## {title}")
                    summary = gr.Markdown()
                    gr.Markdown("### Spans")
                    trace = gr.HTML()
                    with gr.Accordion(f"{title} trace JSON", open=False):
                        trace_json = gr.JSON(label=f"{title} trace")
                    outputs.extend([summary, trace, trace_json])
        inputs = [question, model_mode]
        compare.click(compare_runs, inputs, outputs, api_name="compare")
        question.submit(compare_runs, inputs, outputs, api_visibility="private")
    return demo


def main(argv=None):
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=os.getenv("GRADIO_SERVER_PORT", "7860"))
    args = parser.parse_args(argv)
    create_app().launch(server_name="127.0.0.1", server_port=args.port, share=False, ssr_mode=False)


if __name__ == "__main__":
    main()
