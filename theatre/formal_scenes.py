"""The five formal scenes, written on 2027-01-01 before any model had seen them.

Each pair is (original, alternative). Rules: nobody and nothing from the development scenes; no alternative is red or
blue, which Qwen tends to invent; the original stands on the left or the right in a mixed way.
"""


def _scene(person, looks, obj, colours, person_left, object_left):
    """Description in left-to-right order, so its wording does not show which one is the original."""
    a = lambda s: ("an " if s[0] in "aeiou" else "a ") + s  # noqa: E731
    p = [f"{a(n)} {look}" for n, look in zip(person, looks)]
    o = [a(f"{c} {obj}") for c in colours]
    (pl, pr), (ol, or_) = p if person_left else p[::-1], o if object_left else o[::-1]
    return {"line": f"Give the {person[0]} the {colours[0]} {obj}.", "who": person,
            "what": tuple(f"{c} {obj}" for c in colours),
            "scene": f"On the left stands {pl}. On the right stands {pr}. Between them are two small tables: "
                     f"on the left table {ol}, on the right table {or_}."}


SCENES = {
    "f1": _scene(("king", "ninja"), ("with a gold crown and a long purple robe", "in a dark gray suit and face mask"),
                 "ball", ("red", "black"), True, False),
    "f2": _scene(("knight", "ballerina"), ("in shiny silver armor and helmet", "in a white tutu with her hair in a bun"),
                 "book", ("yellow", "green"), False, True),
    "f3": _scene(("cowboy", "mummy"), ("in a cowboy hat, a brown vest and boots", "wrapped in white bandages"),
                 "vase", ("pink", "brown"), True, True),
    "f4": _scene(("firefighter", "witch"), ("in a yellow fire coat and red helmet", "in a black dress and a pointed black hat"),
                 "bag", ("orange", "green"), False, False),
    "f5": _scene(("sailor", "viking"), ("in a white sailor suit and sailor cap", "with a horned helmet and a long red beard"),
                 "bottle", ("purple", "yellow"), True, False),
}

# Seed of the picture used: the lowest one that shows the right people, objects, colours and positions. f4's second bag
# was first white and nearly invisible on the white background; it became green before any model saw the scene.
PICTURES = {"f1": 0, "f2": 0, "f3": 0, "f4": 0, "f5": 0}
