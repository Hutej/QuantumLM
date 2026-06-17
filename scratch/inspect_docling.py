import json
import inspect
import sys

def get_class_info(cls):
    info = {"methods": [], "properties": [], "doc": inspect.getdoc(cls)}
    for name, member in inspect.getmembers(cls):
        if not name.startswith('_'):
            if inspect.isfunction(member) or inspect.ismethod(member):
                info["methods"].append({"name": name, "doc": inspect.getdoc(member)})
            elif isinstance(member, property):
                info["properties"].append({"name": name, "doc": inspect.getdoc(member)})
    return info

output = {}

try:
    from docling.document_converter import DocumentConverter, ConversionResult
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    output["DocumentConverter"] = get_class_info(DocumentConverter)
    output["ConversionResult"] = get_class_info(ConversionResult)
    output["PdfPipelineOptions"] = get_class_info(PdfPipelineOptions)
except ImportError as e:
    output["error_converter"] = str(e)

try:
    from docling_core.types.doc.document import DoclingDocument
    output["DoclingDocument"] = get_class_info(DoclingDocument)
    
    # Try to get attributes of DoclingDocument which might be annotations
    import typing
    hints = typing.get_type_hints(DoclingDocument)
    output["DoclingDocument_fields"] = {k: str(v) for k,v in hints.items()}
except ImportError as e:
    output["error_core"] = str(e)

with open("inspect_output.json", "w") as f:
    json.dump(output, f, indent=2)
