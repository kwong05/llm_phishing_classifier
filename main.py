import models
import prompt_user

tuple_model_key = prompt_user.prompt_user_for_model()
tuple_model_session = models.create_model_session(tuple_model_key)

dev_prompts = ["You are a highly accurate email phishing detection filter. Determine if the user-provided input is a phishing email or not, starting your response with LEGIT or PHISH"]

samples = [""]



for s in samples:
    for p in dev_prompts:
        print("Prompt: ", p)
        print("Input:", s)
        print(models.prompt_model_openai(tuple_model_session, p, s))
        print("-----------------------------------------------------------------------------------------\n")