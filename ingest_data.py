import json

# sender, subject, body, url

# given a path to a json file, return the corresponding json object
def open_json_file(path):
    fp = open(path)
    data = json.load(fp)
    return data

# given a json object (with multiple email entries), return a list of strings
# where each elem is an email containing sender, subject, body, url (concat together)
def generate_list(json_obj):
    list = []

    for email in json_obj:
        sender = email['Sender']
        subject = email['Subject']
        body = email['Body']
        url = str(email['URL'])

        concat = "Sender: "+ sender + "\nSubject: " + subject + "\nBody: " + body + "\nURLs in email: " + url
        list.append(concat)

    return list
