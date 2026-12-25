"""Facts from the documentation of SWaT and WADI that may not be redistributed. Copy facts.example.json to the path in ICS_FACTS
(default data/restricted/facts.json) and fill it in from the files you received from the data owner."""
import json, os
import config
config.check(["facts"], "restricted_facts.py")
F = json.load(open(os.environ.get("ICS_FACTS", os.path.join(config.RESTRICTED, "facts.json")), encoding="utf-8"))
