from itertools import product
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes

raw = load_diabetes(as_frame=True, scaled=False).frame
raw = raw[['age', 'bmi', 'bp', 'target']].rename(columns={'target': 'progress'})
print('Размер:', raw.shape)
print('Пропуски:\n', raw.isna().sum())
raw = raw.dropna()
print(raw.describe())
limits = raw.median()
data = (raw > limits).astype(int)
print('Границы:\n', limits)
print('Количество состояний:\n', data.apply(pd.Series.value_counts))
nodes = list(data.columns)
edges = [('age', 'bmi'), ('age', 'bp'), ('bmi', 'bp'), ('bmi', 'progress'), ('bp', 'progress')]


def fit(edges):
    graph = nx.DiGraph()
    graph.add_nodes_from(nodes)
    graph.add_edges_from(edges)
    assert nx.is_directed_acyclic_graph(graph)
    tables = {}
    for node in nodes:
        parents = list(graph.predecessors(node))
        table = {}
        for values in product([0, 1], repeat=len(parents)):
            subset = data
            for parent, value in zip(parents, values):
                subset = subset[subset[parent] == value]
            p = (subset[node].sum() + 1) / (len(subset) + 2)
            table[values] = (1-p, p, len(subset))
        tables[node] = (parents, table)
    return tables


def query(tables, target, evidence=None):
    evidence = evidence or {}
    result = [0., 0.]
    for values in product([0, 1], repeat=len(nodes)):
        state = dict(zip(nodes, values))
        if any(state[k] != v for k, v in evidence.items()):
            continue
        p = 1.
        for node, (parents, table) in tables.items():
            p *= table[tuple(state[k] for k in parents)][state[node]]
        result[state[target]] += p
    return [p / sum(result) for p in result]


def empirical(target, evidence):
    subset = data
    for k, v in evidence.items():
        subset = subset[subset[k] == v]
    return subset[target].mean(), len(subset)


model = fit(edges)
for node, (parents, table) in model.items():
    print('\nCPD:', node, 'parents:', parents)
    for values, (p0, p1, n) in table.items():
        print(values, f'P(0)={p0:.4f}, P(1)={p1:.4f}, n={n}')

questions = [('progress', {'bmi': 1}), ('progress', {'bmi': 1, 'bp': 1}), ('bmi', {'progress': 1})]
for target, evidence in questions:
    print('\nЗапрос:', target, evidence)
    print('До:', query(model, target), 'После:', query(model, target, evidence))
    print('По данным:', empirical(target, evidence))

rows = []
for evidence in [{}, {'bmi': 1}, {'bmi': 1, 'bp': 1}, {'bmi': 1, 'bp': 1, 'age': 1}]:
    p0, p1 = query(model, 'progress', evidence)
    rows.append([str(evidence), p0, p1])
result = pd.DataFrame(rows, columns=['evidence', 'P(0)', 'P(1)'])
print('\nЭксперимент:\n', result.to_string(index=False))
result.to_csv('evidence.csv', index=False)
reduced = fit([e for e in edges if e != ('bmi', 'progress')])
print('\nУдаление bmi -> progress:', query(model, 'progress', {'bmi': 1}), query(reduced, 'progress', {'bmi': 1}))
graph = nx.DiGraph(edges)
nx.draw_networkx(graph, pos={'age': (0, 2), 'bmi': (-1, 1), 'bp': (1, 1), 'progress': (0, 0)}, node_size=2600, arrowsize=22, node_color='lightblue')
plt.axis('off')
plt.tight_layout()
plt.savefig('network.png', dpi=160)
plt.close()
