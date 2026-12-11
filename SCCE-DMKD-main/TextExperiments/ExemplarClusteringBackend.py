from collections import Counter

import numpy as np
from scipy.spatial import distance
from sklearn.neighbors import kneighbors_graph
from sklearn.cluster import KMeans
import seaborn as sns
import math, random

''' Gonzalez's algorithm, written by Tarun Sunkaraneni on Kaggle
link: https://www.kaggle.com/barelydedicated/gonzalez-algorithm.
This returns the centroids of the clusters'''
def gonzalez(data, cluster_num, technique = 'max'):
    clusters = []
    clusters.append(data[0]) # let us assign the first cluster point to be first point of the data
    while len(clusters) is not cluster_num:
        if technique is 'max':
            clusters.append(max_dist(data, clusters)) 
        if technique is 'norm':
            clusters.append(norm_dist(data, clusters)) 
        # we add the furthest point from ALL current clusters
    return (clusters)

def kMeans(data, cluster_num):
    kmeans = KMeans(n_clusters=cluster_num, random_state=0).fit(data)
    cluster_centers = kmeans.cluster_centers_.tolist()
    return cluster_centers


'''Given the data and the centroids, return the clusters as indicies
of their respective data points'''
def find_clusters(centroids, data):
    clusters = []
    for i in range(len(centroids)):
        clusters.append([])
    cluster_lookup = {}
    i = 0
    for point1 in data:
        point1 = tuple(point1.tolist())
        min_dist = math.inf
        cluster = -1
        j = 0
        for point2 in centroids:
            point2 = tuple(point2)
            dist = distance.euclidean(point1, point2)
            if dist < min_dist:
                min_dist = dist
                cluster = j
            j += 1  
        clusters[cluster].append(i)
        cluster_lookup[i] = cluster
        i += 1
    return clusters, cluster_lookup

'''Given the data as an nparray and the precomputed clusters, find the
max distances between the points'''
def max_dist(data, clusters):
    distances = np.zeros(len(data)) # we will keep a cumulative distance measure for all points
    for cluster_id, cluster in enumerate(clusters):
        for point_id, point in enumerate(data):
            if distance.euclidean(point,cluster) == 0.0:
                distances[point_id] = -math.inf # this point is already a cluster (obselete)
            if not math.isinf(distances[point_id]):
                # if a point is not obselete, then we add the distance to its specific bin
                distances[point_id] = distances[point_id] + distance.euclidean(point,cluster) 
                # return the point which is furthest away from all the other clusters
    return data[np.argmax(distances)]

'''Greedy set cover algorithm, implemented by Martin Broadhurst
with a small refactor (explicit for loops rather than set comprehension)'''
def set_cover(universe, subsets,limit = None):
    if limit is None:
        limit = len(universe)
    """Find a family of subsets that covers the universal set"""
    elements = set()
    for s in subsets:
        for e in s:
            elements.add(e)
    # Check the subsets cover the universe
    if elements != universe:
        return None
    covered = set()
    cover = []
    compt = 0
    # Greedily add the subsets with the most uncovered points
    while covered != elements:
        subset = max(subsets, key=lambda s: len(s - covered))
        cover.append(subset)
        covered |= subset
        compt+=1
        if compt==limit:
            break
    return cover

def swap_iteration(universe, subsets, limit, clusters):
    if limit < 1:
        raise ValueError("limit must be positive")
    non_empty = [c for c in clusters if c]
    if not non_empty:
        raise ValueError("at least one nonempty cluster is required")
    cover = set_cover(universe, subsets, limit)
    if cover is None:
        raise ValueError("neighborhoods do not cover the universe")
    cluster_sets = [set(c) for c in non_empty]
    elem_to_c = {e: idx for idx, bc in enumerate(cluster_sets) for e in bc}
    sel = [[] for _ in cluster_sets]
    for s in cover:
        if s:
            sel[elem_to_c[next(iter(s))]].append(s)
    cov_c = [set().union(*ss) if ss else set() for ss in sel]
    n = len(universe)
    cur_total = sum(len(c) for c in cov_c)
    base_total = cur_total
    cur_min = min(len(cov_c[c]) / len(cluster_sets[c]) for c in range(len(cluster_sets)))
    trace = [(0, cur_total / n, cur_min, [s for ss in sel for s in ss])]
    step = 0
    while True:
        min_rate, w = min((len(cov_c[c]) / len(cluster_sets[c]), c) for c in range(len(cluster_sets)))
        if len(cov_c[w]) == len(cluster_sets[w]):
            break
        add_s = max((subsets[i] for i in non_empty[w]), key=lambda s: len(s - cov_c[w]))
        gain = len(add_s - cov_c[w])
        if gain == 0:
            break
        best = None
        for d, selected in enumerate(sel):
            if d == w or len(selected) < 2:
                continue
            multiplicity = Counter(e for neighborhood in selected for e in neighborhood)
            for idx, neighborhood in enumerate(selected):
                loss = sum(multiplicity[e] == 1 for e in neighborhood)
                new_rate_d = (len(cov_c[d]) - loss) / len(cluster_sets[d])
                if new_rate_d <= min_rate:
                    continue
                # Prefer the later point on an otherwise identical tie.
                key = (loss, -new_rate_d, d, -idx)
                if best is None or key < best[0]:
                    best = (key, d, idx, loss)
        if best is None:
            break
        _, d, idx, loss = best
        sel[d].pop(idx)
        new_cov_d = set().union(*sel[d])
        cov_c[d] = new_cov_d
        sel[w].append(add_s)
        cov_c[w] = cov_c[w] | add_s
        cur_total += gain - loss
        step += 1
        cur_min = min(len(cov_c[c]) / len(cluster_sets[c]) for c in range(len(cluster_sets)))
        trace.append((step, cur_total / n, cur_min, [s for ss in sel for s in ss]))
    candidates = trace
    if limit >= len(cluster_sets):
        candidates = [r for r in trace if r[2] > 0]
        if not candidates:
            raise RuntimeError("Swap trace did not find a fully represented solution")
    max_min = max(r[2] for r in trace)
    selected_step, _, _, cover = min(
        candidates, key=lambda r: math.hypot(base_total / n - r[1], max_min - r[2])
    )
    return cover, trace, selected_step


'''Create sets from the k-Nearest graph. This is referenced as
N in Davidson et al 2020'''
def find_N(kng):
    N = [None] * len(kng)
    for i in range(len(N)):
        # Find all indicies of 1, incidating a neighbor
        indices = [j for j, x in enumerate(kng[i]) if x == 1]
        N[i] = set(indices)
    return N

'''Find exemplar list based off set cover and epsilon neighbors
This is referenced as Y in Davidson et al 2002'''
def find_Y(S, N):
    Y = []
    i = 0
    for n in S:
        Y.append(N.index(n))
    return Y

'''Ground exemplars in respect to their partitions'''
def find_exemplars(Y, partitions):
    exemplars = []
    for i in range(len(partitions)):
        exemplars.append([])
    for exemplar in Y:
        i = 0
        for partition in partitions:
            if exemplar in partition:
                exemplars[i].append(exemplar)
                break
            i += 1
    count = 0
    for cluster in exemplars:
        count += len(cluster)
    return exemplars

'''For y in Y, reassign epsilon neighbors of y to the cluster of y so
long as they are not exemplars themselves'''
def reassign_clusters(Y, N, clusters, cluster_lookup):
    visited = []
    for exemplar in Y:
        neighbors = N[exemplar]
        for neighbor in neighbors:
            if neighbor not in Y and neighbor not in visited:
                clusters[cluster_lookup[neighbor]].remove(neighbor)
                clusters[cluster_lookup[exemplar]].append(neighbor)
                visited.append(neighbor)
    # Remove empty clusters
    filter(lambda a: a != [], clusters)
    return clusters
