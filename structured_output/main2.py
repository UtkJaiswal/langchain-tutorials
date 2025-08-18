from typing import TypedDict, Annotated, Optional
from langchain.chat_models import init_chat_model
import os
from dotenv import load_dotenv

load_dotenv()

os.environ['GOOGLE_API_KEY'] = os.getenv('GEMINI_API_KEY')

class Joke(TypedDict):
    """Joke to tell user"""

    setup: Annotated[str,...,'The setup of the joke']

    # str is type, followed by default value followed by description
    # Alternatively we could have done

    # setup: str
    # setup: Annotated[str, ...]
    # setup: Annotated[str, "foo"]

    punchline: Annotated[str, ..., "The punchline of the joke"]
    rating: Annotated[Optional[int], None, "How funny is the joke from 1 to 10"]


llm = init_chat_model(model='gemini-2.5-flash', model_provider='google_genai', configurable_fields={"api_key": os.getenv('GEMINI_API_KEY')})

structured_llm = llm.with_structured_output(Joke)

res = structured_llm.invoke("Tell me a joke about Human")

print(res)