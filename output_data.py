import json

banana = [True, False, None]

# given a list of boolean results, output a list that says True, False, None
def output_text(results_list):
    f = open('output.txt', 'w')
    for result in results_list:
        f.write(f"{result}\n")

# similar to output_text, but output a list that says "Legit", "Phish", or "Error"
def output_text_human(results_list):
    f = open('output_human.txt', 'w')
    for result in results_list:
        if result == True:
            f.write("Phish\n")
        elif result == False:
            f.write("Legit\n")
        else:
            f.write("Error\n")

# given a list of time deltas, output the deltas to a file
def output_deltas(deltas_list):
    f = open('latencies.txt', 'w')
    for delta in deltas_list:
        f.write(f"{delta}\n")
