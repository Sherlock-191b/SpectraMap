from pathlib import Path


def build_report_data(
    dataset,
    state,
    fit_result,
    history,
) -> dict:
    """Reserve API for collecting reproducible 1D report content."""
    raise NotImplementedError(
        "1D report export will be implemented after "
        "the complete 1D workflow is connected and tested."
    )


def create_report_figure(
    canvas,
):
    """Reserve API for capturing the completed 1D plot."""
    raise NotImplementedError(
        "1D report export will be implemented after "
        "the complete 1D workflow is connected and tested."
    )


def build_report_text(
    report_data: dict,
) -> list[str]:
    """Reserve API for formatting report paragraphs."""
    raise NotImplementedError(
        "1D report export will be implemented after "
        "the complete 1D workflow is connected and tested."
    )


def export_report_pdf(
    output_path: str | Path,
    report_data: dict,
) -> Path:
    """Reserve API for PDF report generation."""
    raise NotImplementedError(
        "1D PDF report export will be implemented "
        "after the complete 1D workflow is connected "
        "and tested."
    )


def export_report_html(
    output_path: str | Path,
    report_data: dict,
) -> Path:
    """Reserve API for HTML report generation."""
    raise NotImplementedError(
        "1D HTML report export will be implemented "
        "after the complete 1D workflow is connected "
        "and tested."
    )