import os
import getpass
from langchain.chat_models import init_chat_model
from typing import Optional
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()



if not os.environ.get('GOOGLE_API_KEY'):
    os.environ['GOOGLE_API_KEY'] = os.getenv('GEMINI_API_KEY')


llm = init_chat_model(model='gemini-2.5-flash', model_provider='google_genai', configurable_fields={"api_key": os.getenv('GEMINI_API_KEY')})


class Joke(BaseModel):
    """Joke to tell user"""

    setup: str = Field(description='The setup of the joke')
    punchline: str = Field(description='The punchline to the joke')
    rating: Optional[int] = Field(
        default=None, description='How funny the joke is, from 1 to 10'
    )


structured_llm = llm.with_structured_output(Joke)

res = structured_llm.invoke("Tell me a joke about Humans")

print(res)