import models
import prompt_user
import ingest_data
import output_data
import time

tuple_model_key = prompt_user.prompt_user_for_model()
tuple_model_session = models.create_model_session(tuple_model_key)


path = input("Provide a path to the data to test. ")
jso = ingest_data.open_json_file(path)
samples = ingest_data.generate_list(jso)

dev_prompts = ["You are a highly accurate email phishing detection filter. Determine if the user-provided input is a phishing email or not, starting your response with LEGIT or PHISH"]
results = [] # True means that it is classed as phishing; otherwise, False or None (something went wrong)
latency = []

for p in dev_prompts:
    for s in samples:
        print("Prompt: ", p)
        print("Input:", s)

        time_start = time.time()
        result = models.prompt_model_openai(tuple_model_session, p, s)
        time_end = time.time()

        print(result)

        if result.startswith("PHISH"):
            results.append(True)
        elif result.startswith("LEGIT"):
            results.append(False)
        else:
            results.append(None)

        latency.append(time_end - time_start)

        print("-----------------------------------------------------------------------------------------\n")

output_data.output_text_human(results)
output_data.output_deltas(latency)

print("To recap, the path used was: ", path)