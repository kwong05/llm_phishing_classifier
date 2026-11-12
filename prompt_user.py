import consts
import os

# terminal prompt to select model. Returns tuple of (selected_model, api_key), where
# selected_model is consts.HAIKU_ID or consts.LUNA_ID
# and api_key is the API key

def prompt_user_for_model():
    while True:
        try:
            model_select = int(input("Select from Anthropic's Claude Haiku 5.5 (0) or OpenAI's GPT-6 Luna (1): "))
        except:
            print("That doesn't appear to be a valid number. Try again.")
            continue

        if (model_select == 0):
            selected_model = consts.HAIKU_ID
            api_key = os.environ.get("API_KEY_ANTHROPIC")
            break
        elif (model_select == 1):
            selected_model = consts.LUNA_ID
            api_key = os.environ.get("API_KEY_OPENAI")
            break
        else:
            print("Invalid option selected. Please try again.")

    if (api_key is None):
        print("The selected model doesn't seem to have an associated API key. Check your .env and try again.")

    return (selected_model, api_key)