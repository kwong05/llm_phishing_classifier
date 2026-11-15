import consts
import os

from openai import OpenAI

# accepts the tuple from prompt_user_for_model
def create_model_session(model_tuple):
    model_id, api_key = model_tuple

    os.environ['OPENAI_API_KEY'] = api_key
    if model_id == consts.LUNA_ID:
        model_obj = OpenAI()

    # TODO add stuff for anthropic? currently OpenAI only
    elif model_id == consts.HAIKU_ID:
        pass


    return (model_id, model_obj)

def prompt_model_openai(tuple_model_session, dev_prompt, user_sample):
    # developer is us
    # user is sample

    model_obj = tuple_model_session[1]

    response = model_obj.responses.create(
        model="gpt-6-luna",
        reasoning={"effort":"max"}, # TODO different reasoning levels?
        input=[
            {"role":"developer", "content": dev_prompt},
            {"role":"user", "content": user_sample}
        ]
    )

    return response.output_text