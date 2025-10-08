from langchain.tools import StructuredTool
from pydantic.v1 import BaseModel

def write_report(filename: str, html: str):
    with open(filename, "w") as f:
        f.write(html)

class WriteReportArgsSchema(BaseModel):
    filename: str
    html: str


tool = StructuredTool.from_function(
    name="write_report",
    description="Write an HTML file to a disk. Use this tool whenever someone asks you a report.",
    func=write_report,
    args_schema=WriteReportArgsSchema
)