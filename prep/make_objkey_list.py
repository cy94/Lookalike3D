"""List the (scene_id, obj_id) keys of all objects in the given pairs caches.

The crop/visibility step uses this list to process only the annotated objects.
Usage: python prep/make_objkey_list.py --pairs <root>/pairs_cache/*.json --out <root>/objkeys.json
"""
import argparse
import json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--pairs', nargs='+', required=True, help='pairs cache JSON files')
p.add_argument('--out', required=True, help='output JSON: list of [scene_id, obj_id]')
args = p.parse_args()

obj_keys = set()
for path in args.pairs:
    with open(path) as f:
        pairs = json.load(f)
    keys = {tuple(s[k]) for s in pairs for k in ('obj_key1', 'obj_key2')}
    print(f'{path}: {len(pairs)} pairs, {len(keys)} objects')
    obj_keys |= keys

with open(args.out, 'w') as f:
    json.dump(sorted(obj_keys), f)
print(f'Saved {len(obj_keys)} object keys to {args.out}')
