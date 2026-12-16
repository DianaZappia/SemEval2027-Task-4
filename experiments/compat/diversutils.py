from math import exp, log

DF_ENTROPY_SHANNON_WEAVER = "entropy"
DF_INDEX_RICHNESS = "richness"
DF_INDEX_SHANNON_EVENNESS = "evenness"

_graphs = []


def create_empty_graph(_nodes, _dimensions):
    _graphs.append([])
    return len(_graphs) - 1


def add_node(graph, count):
    _graphs[graph].append(count)


def compute_relative_proportion(_graph):
    return None


def individual_measure(graph, measure):
    counts = _graphs[graph]
    total = sum(counts)
    entropy = -sum(count / total * log(count / total) for count in counts)
    richness = len(counts)
    if measure == DF_ENTROPY_SHANNON_WEAVER:
        return entropy, exp(entropy)
    if measure == DF_INDEX_RICHNESS:
        return float(richness), float(richness)
    evenness = entropy / log(richness) if richness > 1 else 0.0
    return evenness, evenness
