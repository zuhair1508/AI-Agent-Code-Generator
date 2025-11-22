from llama_index.llms.ollama import Ollama
from llama_parse import LlamaParse
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, PromptTemplate
from llama_index.core.embeddings import resolve_embed_model
from llama_index.core.tools import QueryEngineTool, ToolMetadata
from llama_index.core.agent import ReActAgent
from pydantic import BaseModel
from llama_index.core.outpur_parsers import PydanticOutputParser
from llama_index.core.query_pipeline import QueryPipeline
from prompts import context, code_parser_template
from code_reader import code_reader
import os
from dotenv import load_dotenv
import ast

# Load environment variables
load_dotenv()

# Parser
parser = LlamaParse(
    api_key=os.environ["LLAMA_CLOUD_API_KEY"],
    result_type="markdown"
    )

file_extractor = {".pdf": parser}
documents = SimpleDirectoryReader("./data", file_extractor=file_extractor).load_data()

# Load data to vector store index and create embeddings
embed_model = resolve_embed_model("local:BAAI/bge-m3")
vector_index = VectorStoreIndex.from_documents(documents=documents, embed_model=embed_model)

# Initialize llm
llm = Ollama(
    model = "llama3.2:1b",
    base_url="http://127.0.0.1:11434",
    request_timeout = os.environ["DEFAULT_REQUEST_TIMEOUT"],
    context_window = 2048     # Manually set the context window to limit memory usage
)
codellm = Ollama(
    model = "codellama",
    request_timeout = os.environ["DEFAULT_REQUEST_TIMEOUT"],
    context_window = 2048
)

# Query Engine
query_engine = vector_index.as_query_engine(llm=llm)

tools = [
    QueryEngineTool(
        query_engine=query_engine,
        metadata=ToolMetadata(
            name="api_documentation",
            description="this gives documentation about code for an API. Use this for reading documentations for APIs."
        ),
    ),
    code_reader,
]

# Agent
agent = ReActAgent.from_tools(
    tools = tools,
    llm = codellm,
    verbose = True,
    context = context
)

# Output Parsing
class CodeOutput(BaseModel):
    code: str
    description: str
    filename: str

parser = PydanticOutputParser(CodeOutput)
json_prompt_str = parser.format(code_parser_template)
json_prompt_tmpl = PromptTemplate(json_prompt_str)
output_pipeline = QueryPipeline(chain=[json_prompt_tmpl, llm=llm])

while (prompt := input("Enter a prompt (q to quit): ")) != "q":
    retries = 0

    while retries < 3:
        try:
            result = agent.query(prompt)
            next_result = output_pipeline.run(response = result)
            cleaned_json = ast.literal_eval(next_result).replace("assistant:", "")
        except Exception as e:
            retries += 1
            print(f"Error occured, retry #{retries}:", e)

    if retries >= 3:
        print(f"Unable to process request, try again")
        continue

    print('Code Generated')
    print(cleaned_json["code"])
    print("\n\nDescription:", cleaned_json["description"])
    filename = cleaned_json["filename"]

    try:
        with open(os.path.join("output", filename), "w") as f:
            f.write(cleaned_json["code"])
        print("Saved file", filename)
    except:
        print("Error saving file...")

