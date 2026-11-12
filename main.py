import os

from anthropic import Anthropic
from openai import OpenAI

system_prompt = "You are an email filter that classifies incoming messages based on whether or not they are phishing, at a high level of accuracy. For the message below, use your best judgement to classify it as PHISH or LEGIT. Return only one of those two labels."

# model and API key selection
HAIKU = 0   # Anthropic Claude Haiku 5.5
LUNA = 1    # OpenAI GPT-6 Luna

while True:
    try:
        model_select = int(input("Select from Anthropic's Claude Haiku 5.5 (0) or OpenAI's GPT-6 Luna (1): "))
    except:
        print("That doesn't appear to be a valid number. Try again.")
        continue

    if (model_select == 0):
        selected_model = HAIKU
        api_key = os.environ.get("API_KEY_ANTHROPIC")
        break
    elif (model_select == 1):
        selected_model = LUNA
        api_key = os.environ.get("API_KEY_OPENAI")
        break
    else:
        print("Invalid option selected. Please try again.")



