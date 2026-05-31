from __future__ import annotations


def generate_report(results: dict, output_path: str | None = None) -> str:
    lines = ["# Thoth Evaluation Report\n"]

    is_compare = any(isinstance(v, dict) for v in results.values())

    if is_compare:
        strategies = list(results.keys())
        metrics = list(list(results.values())[0].keys())

        header = "| Strategy | " + " | ".join(m for m in metrics) + " |"
        sep = "| --- | " + " | ".join("---" for _ in metrics) + " |"
        lines.append(header)
        lines.append(sep)

        for name, scores in results.items():
            row = f"| {name} | " + " | ".join(f"{scores[m]:.4f}" for m in metrics) + " |"
            lines.append(row)
    else:
        for metric, value in results.items():
            if isinstance(value, float):
                lines.append(f"- **{metric}**: {value:.4f}")
            else:
                lines.append(f"- **{metric}**: {value}")

    report = "\n".join(lines) + "\n"

    if output_path:
        with open(output_path, "w") as f:
            f.write(report)

    return report
