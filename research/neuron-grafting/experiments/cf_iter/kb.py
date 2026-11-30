"""H117: the knowledge a small model needs to route and decide a web shop's support tickets, as rows.
Five areas, each a fact about a subject with a fixed set of answers: two the model cannot know (made-up products) and
three it may know (real). `rows(area, kind, book)` gives harness rows; kind "ask" (wordings a fit may read), "held"
(wordings no fit reads, one look), "use" (a decision that needs the fact and a rule, with other option texts).
Run this file for its self-check."""
import random

DESKS = sorted(["Lagos desk", "Oslo desk", "Lima desk", "Hanoi desk", "Perth desk", "Quito desk"])
RETURN = ["can be returned within 30 days", "exchange only", "cannot be returned"]
EU = ["inside the European Union", "outside the European Union"]
CONT = ["Africa", "Asia", "Europe", "North America", "Oceania", "South America"]
BATT = ["contains a lithium battery", "no battery inside"]

IN_EU = ["Austria", "Belgium", "Bulgaria", "Croatia", "Cyprus", "Czechia", "Denmark", "Estonia", "Finland", "France", "Germany", "Greece", "Hungary",
         "Ireland", "Italy", "Latvia", "Lithuania", "Luxembourg", "Malta", "Netherlands", "Poland", "Portugal", "Romania", "Slovakia", "Slovenia",
         "Spain", "Sweden"]
OUT_EU = ["Norway", "Switzerland", "Iceland", "United Kingdom", "Serbia", "Turkey", "Ukraine", "Albania", "Bosnia and Herzegovina", "Montenegro",
          "North Macedonia", "Moldova", "Liechtenstein", "Andorra", "Monaco", "Belarus", "Georgia", "Armenia", "Kosovo", "San Marino", "Canada",
          "Japan", "Brazil", "Australia", "Morocco", "India", "Mexico"]
WORLD = {"Africa": ["Nigeria", "Kenya", "Egypt", "Ghana", "Morocco", "Ethiopia", "Senegal", "Tanzania"],
         "Asia": ["Japan", "Vietnam", "Thailand", "India", "Indonesia", "Mongolia", "Nepal", "Malaysia"],
         "Europe": ["Portugal", "Poland", "Norway", "Greece", "Austria", "Finland", "Hungary", "Ireland"],
         "North America": ["Canada", "Mexico", "Cuba", "Guatemala", "Panama", "Jamaica", "Honduras", "Costa Rica"],
         "Oceania": ["Australia", "New Zealand", "Fiji", "Samoa", "Tonga", "Papua New Guinea", "Vanuatu", "Palau"],
         "South America": ["Brazil", "Chile", "Peru", "Colombia", "Argentina", "Uruguay", "Bolivia", "Ecuador"]}
WITH = ["smartphone", "laptop", "tablet", "power bank", "wireless earbuds", "e-bike", "electric scooter", "smartwatch", "cordless drill",
        "camera drone", "digital camera", "e-reader", "Bluetooth speaker", "cordless vacuum cleaner", "handheld game console", "hoverboard",
        "action camera", "fitness tracker", "robot vacuum", "wireless headphones", "e-cigarette", "portable GPS device",
        "electric skateboard", "cordless leaf blower", "rechargeable bike light"]
WITHOUT = ["paperback book", "cotton T-shirt", "ceramic mug", "wooden chair", "frying pan", "yoga mat", "HDMI cable", "canvas backpack",
           "sunglasses", "paper notebook", "bed sheet", "football", "jigsaw puzzle", "wine glass", "umbrella", "phone case",
           "screen protector", "USB cable", "mouse pad", "garden hose", "scented candle", "picture frame", "bath towel", "running shoes",
           "coffee beans"]


def products(n=90):
    """(written products, look-alike names nothing is written about): the H82 name generator, another seed."""
    from facts import names
    every = names(2 * n, seed=17)
    return every[:n], every[n:]


def areas():
    prod, _ = products()
    return {
        "desk": {"labels": DESKS, "facts": {p: DESKS[i % 6] for i, p in enumerate(prod)}, "note": "{s} is handled by the {v}.",
                 "ask": [("A customer is asking about {}.", "Which desk handles this product?"), ("Ticket: problem with my {} order.", "Route this ticket to the right desk."),
                         ("{}", "Which desk is responsible for this product?"), ("Hi, I bought a {} last week and need help.", "Pick the desk that owns this product.")],
                 "held": [("Can someone help me with the {}? It stopped working.", "Where should this message go?"),
                          ("Order 48213, item: {}, status: delayed.", "Select the desk in charge of the item.")],
                 "use": ([("My {} came with a cracked screen, who can I talk to?", "Which city's team gets this ticket?"),
                          ("Invoice question about the {}.", "Forward the ticket to the team in which city?")], {d: d.split()[0] for d in DESKS})},
        "return": {"labels": RETURN, "facts": {p: RETURN[(i // 6) % 3] for i, p in enumerate(prod)}, "note": "The {s} {v}.",
                   "ask": [("A customer is asking about the {}.", "What is the return rule for this product?"), ("Product: {}", "Which return policy applies to this product?"),
                           ("Question about sending back a {}.", "Pick the return rule of this product."), ("I ordered a {} yesterday.", "Which return rule does this item have?")],
                   "held": [("Is it possible to send the {} back if I do not like it?", "State the product's return rule."),
                            ("Order 77120, item: {}.", "Select the return policy of the item.")],
                   "use": ([("Customer wants to send back the {} they bought 10 days ago, unopened.", "What should the agent do?"),
                            ("Return request: one {}, delivered last week.", "Choose the agent's next step.")],
                           dict(zip(RETURN, ["Accept the return and refund the customer", "Offer an exchange, no refund", "Decline the return"])))},
        "eu": {"labels": EU, "facts": {**{c: EU[0] for c in IN_EU}, **{c: EU[1] for c in OUT_EU}}, "note": "{s} is {v}.",
               "ask": [("The customer lives in {}.", "Is this country inside or outside the European Union?"), ("Delivery country: {}", "Where is this country?"),
                       ("A new order came in from {}.", "Is the country a member of the EU?"), ("{}", "Pick the right statement about this country.")],
               "held": [("We got a question from a shop in {}.", "Is that country an EU member state?"), ("Billing address: Main Street 5, {}.", "Select what is true of the country.")],
               "use": ([("Our warehouse in Germany ships an order to {}.", "Does the parcel need a customs declaration?"),
                        ("New order, packed in our German warehouse, delivery address in {}.", "Pick the right shipping paperwork.")],
                       dict(zip(EU, ["No customs declaration is needed", "A customs declaration is needed"])))},
        "continent": {"labels": CONT, "facts": {c: k for k, cs in WORLD.items() for c in cs}, "note": "{s} is in {v}.",
                      "ask": [("The customer lives in {}.", "On which continent is this country?"), ("Delivery country: {}", "Pick the continent of this country."),
                              ("A new order came in from {}.", "Which continent does it ship to?"), ("{}", "Which continent?")],
                      "held": [("We got a question from a shop in {}.", "On which continent is the shop?"), ("Billing address: Main Street 5, {}.", "Select the continent.")],
                      "use": None},
        "battery": {"labels": BATT, "facts": {**{c: BATT[0] for c in WITH}, **{c: BATT[1] for c in WITHOUT}}, "note": "Product type {s}: {v}.",
                    "ask": [("The customer ordered this item: {}.", "Which statement is true of this product?"), ("Item: {}", "Does this product hold a lithium battery?"),
                            ("Question about this product: {}.", "Pick what is true of the item."), ("Please pack: {}.", "What does this item contain?")],
                    "held": [("Somebody wants to return this: {}.", "Choose the true statement about the item."), ("Stock check: {}, 14 pieces.", "Is there a lithium battery in it?")],
                    "use": ([("Order to send by air freight: {}.", "Which label does the parcel need?"),
                             ("An air parcel is ready. Content: {}.", "Pick the label for this parcel.")],
                            dict(zip(BATT, ["A dangerous-goods label", "No special label"])))},
    }


# decision wordings added for H117f. 0 and 1 are the ones H117a to H117e used; 2 to 4 are for fits, 5 is held
USE_MORE = {
    "return": [("The buyer asks to return the {}; it arrived three days ago.", "How should the agent answer the return request?"),
               ("Return ticket for item {}.", "Which action is right for this return?"),
               ("A customer no longer wants the {} they received.", "Select the correct handling of the return."),
               ("Message: I would like to give back my {}, please.", "Decide how to handle this.")],
    "eu": [("Shipment from our German warehouse to a customer in {}.", "Is customs paperwork required?"),
           ("Destination of the parcel: {}. Origin: Germany.", "Which statement about customs is right?"),
           ("We are sending goods from Germany to {}.", "Choose what applies to this shipment."),
           ("A parcel leaves Germany for {} tomorrow.", "Decide on the customs paperwork.")],
    "battery": [("Air shipment, content: {}.", "Does this parcel need a dangerous-goods label?"),
                ("Packing list for air transport: {}.", "Choose the right label."),
                ("This goes by plane: {}.", "What labelling applies?"),
                ("Courier pickup by air, item: {}.", "Decide on the label.")],
}


def rows(area, kind, book=False, subjects=None):
    """One row per subject, wording and option order (two orders: a seeded shuffle and its reverse). `book`: the fact
    stands in the prompt as one line (open book); without it the row carries "subject", where a fact is written."""
    a, out = areas()[area], []
    wordings, show = (a[kind], {v: v for v in a["labels"]}) if kind != "use" else (a["use"][0] + USE_MORE.get(area, []), a["use"][1])
    for s in subjects or a["facts"]:
        v = a["facts"].get(s, a["labels"][0])  # a name with no fact (a look-alike): the gold is a placeholder, read only what changes
        for w, (state, ask) in enumerate(wordings):
            opts = [show[x] for x in a["labels"]]
            random.Random(f"{area}:{kind}:{s}:{w}").shuffle(opts)
            for o, order in enumerate((opts, opts[::-1])):
                text = state.format(s)
                r = {"id": f"{area}:{kind}:{s}:{w}:{o}", "group_id": s, "task_id": f"kb-{area}", "history": "", "instruction": ask, "options": order,
                     "gold": show[v], "area": area, "name": s, "wording": w,
                     "utterance": "Note: " + a["note"].format(s=s, v=v) + "\n" + text if book else text}
                out.append(r if book else {**r, "subject": s})
    return out


def halves(area):
    """(subjects a skill is fitted on, subjects kept out), half of every answer's subjects: the split of H117e and H117f."""
    a, by = areas()[area], {}
    for s in a["facts"]:
        by.setdefault(a["facts"][s], []).append(s)
    for v in by.values():
        random.Random(f"{area}:{len(v)}").shuffle(v)
    return [s for v in by.values() for s in v[:len(v) // 2]], [s for v in by.values() for s in v[len(v) // 2:]]


def bare(tag, s, state):
    """A subject in one sentence, as a row whose pass is only read at the subject (the question does not matter)."""
    return {"id": f"{tag}:{s}:{state}", "group_id": s, "task_id": "kb-ctx", "history": "", "utterance": state.format(s), "subject": s, "name": s,
            "instruction": "Which statement is true?", "options": ["the first", "the second"], "gold": "the first"}


def states(s, kinds):
    """The sentences of `kinds` ("ask", "held", "use") a subject appears in: those of its own areas; a made-up name
    gets the product areas' sentences."""
    A = areas()
    real = A["eu"]["facts"] | A["continent"]["facts"] | A["battery"]["facts"]
    return [st for a in A if s in A[a]["facts"] or a in ("desk", "return") and s not in real
            for k in kinds for st, _ in (A[a][k] if k != "use" else (A[a]["use"] or [[]])[0])]


def fit_ctx(s):
    from facts import PREFIX
    return sorted(set(states(s, ["ask"]) + [p + "{}." for p in PREFIX]))


if __name__ == "__main__":
    A = areas()
    assert len(IN_EU) == 27 == len(OUT_EU) and not set(IN_EU) & set(OUT_EU) and not set(WITH) & set(WITHOUT)
    for k, a in A.items():
        n = [list(a["facts"].values()).count(v) for v in a["labels"]]
        assert min(n) == max(n), (k, n)  # balanced: always answering one label is chance
        for kind in ("ask", "held") + (("use",) if a["use"] else ()):
            closed, opened = rows(k, kind), rows(k, kind, True)
            assert len(closed) == len(opened) == len(a["facts"]) * len(a[kind] if kind != "use" else a["use"][0] + USE_MORE.get(k, [])) * 2
            assert all(r["gold"] in r["options"] and r["subject"] in r["utterance"] for r in closed) and all("subject" not in r and r["utterance"].startswith("Note: ") for r in opened)
        print(k, len(a["facts"]), "facts,", len(a["labels"]), "answers,", len(rows(k, "ask")), "ask rows;", rows(k, "ask", True)[0]["utterance"].replace("\n", " | "))
    desk, ret = A["desk"]["facts"], A["return"]["facts"]
    assert len({(desk[p], ret[p]) for p in desk}) == 18  # a product's desk says nothing about its return rule
