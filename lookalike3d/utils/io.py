import json


def load_json(path):
    with open(path) as f:
        return json.load(f)


def write_json(path, data):
    with open(path, "w") as f:
        f.write(json.dumps(data, indent=4))


def read_txt_list(path):
    with open(path) as f:
        return f.read().splitlines()
