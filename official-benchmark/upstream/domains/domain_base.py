"""Single-shot prompt assembly extracted from the upstream DomainBase. Provider calls are supplied by our CLI adapter."""
from pathlib import Path
from utils_context import stringify_context, format_file_names_for_prompt


class DomainBase:
    def __init__(self, prompt_file):
        self.prompt_template = (Path(__file__).resolve().parents[1] / prompt_file).read_text(encoding="utf-8")
        self.samples_folder = str(Path(__file__).resolve().parents[2] / "samples") + "/"

    def prepare_prompt(self, current_context, target_state, edit_operation, **kwargs):
        context_str = stringify_context(current_context)
        target_context = target_state["context"]
        file_names = format_file_names_for_prompt(target_context)
        
        prompt_populated = self.prompt_template.replace("[[INPUT_CONTEXT]]", context_str).replace("[[FILE_NAMES]]", file_names).replace("[[EDITING_OPERATION]]", edit_operation)
        return prompt_populated
