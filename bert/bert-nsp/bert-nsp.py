def create_nsp_pairs(documents: list, pair_specs: list) -> list:
    """
    Returns sentence_a, sentence_b, and is_next dictionaries in a list.
    """
    nsp =  []
    for spec in pair_specs : 
        doc = {}
        doc["sentence_a"] = documents[spec.get("doc_a")][spec.get("sent_a")]
        doc["sentence_b"] = documents[spec.get("doc_b")][spec.get("sent_b")]
        is_next =( spec.get("doc_a") == spec.get("doc_b")) & (spec.get("sent_a") == (spec.get("sent_b") - 1))
        doc["is_next"] = int(is_next)
        nsp.append(doc)
    return nsp