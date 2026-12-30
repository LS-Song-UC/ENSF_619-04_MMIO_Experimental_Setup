"""Development items for the full chain: voice -> StresSLM -> Qwen -> FLUX. Not formal stimuli."""

ITEMS = {
    "t1": dict(line="Give the chef the green box.", who=("chef", "pirate"), what=("green box", "purple box"),
               scene="On the left stands a chef in a white hat and white jacket. On the right stands a pirate with a "
                     "black pirate hat and an eye patch. Between them are two small tables: on the left table a green "
                     "box, on the right table a purple box."),
    "t2": dict(line="Give the nurse the red umbrella.", who=("nurse", "astronaut"), what=("red umbrella", "yellow umbrella"),
               scene="On the left stands a nurse in light blue scrubs with a stethoscope. On the right stands an astronaut "
                     "in a white space suit and helmet. Between them are two small tables: on the left table a closed red "
                     "umbrella, on the right table a closed yellow umbrella."),
    "t3": dict(line="Give the clown the blue cup.", who=("clown", "farmer"), what=("blue cup", "orange cup"),
               scene="On the left stands a clown with a red nose and curly rainbow hair. On the right stands a farmer in "
                     "denim overalls and a straw hat. Between them are two small tables: on the left table a blue cup, on "
                     "the right table an orange cup."),
}


def truth(item: str, stressed: str) -> dict:
    """What a correct chain should end with: the recipient, the object, and the corrected line."""
    it = ITEMS[item]
    who, what = it["who"], it["what"]
    if stressed == who[0]:
        r, o = who[1], what[0]
    elif stressed == what[0].split()[0]:
        r, o = who[0], what[1]
    else:
        raise ValueError(f"{stressed!r} is not a key word of {item}")
    return dict(recipient=r, object=o, result=f"Give the {r} the {o}.")
