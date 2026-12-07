# distutils: language=c++
# cython:language_level=3
from libcpp.vector cimport vector

cdef class MinMaxStatsList:
    cdef CMinMaxStatsList *cmin_max_stats_lst

    def __cinit__(self, int num):
        self.cmin_max_stats_lst = new CMinMaxStatsList(num)

    def set_delta(self, float value_delta_max):
        self.cmin_max_stats_lst[0].set_delta(value_delta_max)

    def __dealloc__(self):
        del self.cmin_max_stats_lst

cdef class ResultsWrapper:
    cdef CSearchResults cresults

    def __cinit__(self, int num, int root_offset=0):
        self.cresults = CSearchResults(num)
        self.cresults.root_offset = root_offset

    def sibling_actions(self, int width):
        if width < 1:
            raise ValueError("Sibling batch width must be positive")
        return self.cresults.sibling_actions(width)

    def get_search_len(self):
        return self.cresults.search_lens

cdef class Roots:
    cdef int root_num
    cdef CRoots *roots

    def __cinit__(self, int root_num, vector[vector[int]] legal_actions_list):
        self.root_num = root_num
        self.roots = new CRoots(root_num, legal_actions_list)

    def prepare(self, float root_noise_weight, list noises, list value_prefix_pool, list policy_logits_pool,
                vector[int] & to_play_batch):
        self.roots[0].prepare(root_noise_weight, noises, value_prefix_pool, policy_logits_pool, to_play_batch)

    def prepare_no_noise(self, list value_prefix_pool, list policy_logits_pool, vector[int] & to_play_batch):
        self.roots[0].prepare_no_noise(value_prefix_pool, policy_logits_pool, to_play_batch)

    def get_trajectories(self):
        return self.roots[0].get_trajectories()

    def get_distributions(self):
        return self.roots[0].get_distributions()

    def get_values(self):
        return self.roots[0].get_values()

    def clear(self):
        self.roots[0].clear()

    def __dealloc__(self):
        del self.roots

    @property
    def num(self):
        return self.root_num

cdef class LeafBatch:
    """Select a round of distinct leaves, then commit their completed predictions."""
    cdef CLeafBatch batch
    cdef Roots roots
    cdef MinMaxStatsList stats
    cdef float discount
    cdef bint committed

    def __init__(self, Roots roots, MinMaxStatsList stats, vector[int] limits,
                 int pb_c_base, float pb_c_init, float discount, bint deterministic):
        if self.roots is not None:
            raise RuntimeError("A leaf batch can only be initialized once")
        if (limits.size() != roots.roots[0].roots.size() or roots.root_num != stats.cmin_max_stats_lst.num
                or any(limit < 0 for limit in limits)):
            raise ValueError("Leaf batch limits must match the prepared roots")
        self.roots = roots
        self.stats = stats
        self.discount = discount
        self.batch.select(roots.roots, stats.cmin_max_stats_lst, limits, pb_c_base, pb_c_init, discount, deterministic)

    def requests(self):
        return self.batch.parent_indices, self.batch.root_indices, self.batch.actions, self.batch.depths

    def commit(self, vector[int] indices, vector[float] rewards, vector[float] values, vector[vector[float]] policies):
        if self.committed:
            raise RuntimeError("Leaf batch was already committed")
        self.batch.commit(self.roots.roots, self.stats.cmin_max_stats_lst, self.discount, indices, rewards, values, policies)
        self.committed = True

cdef class Node:
    cdef CNode cnode

    def __cinit__(self):
        pass

    def __cinit__(self, float prior, vector[int] & legal_actions):
        pass

    def expand(self, int to_play, int current_latent_state_index, int batch_index, float value_prefix,
               list policy_logits):
        cdef vector[float] cpolicy = policy_logits
        self.cnode.expand(to_play, current_latent_state_index, batch_index, value_prefix, cpolicy)

def batch_backpropagate(int current_latent_state_index, float discount_factor, list value_prefixs, list values, list policies,
                         MinMaxStatsList min_max_stats_lst, ResultsWrapper results, list to_play_batch):
    cdef int i
    cdef vector[float] cvalue_prefixs = value_prefixs
    cdef vector[float] cvalues = values
    cdef vector[vector[float]] cpolicies = policies

    cbatch_backpropagate(current_latent_state_index, discount_factor, cvalue_prefixs, cvalues, cpolicies,
                          min_max_stats_lst.cmin_max_stats_lst, results.cresults, to_play_batch)

def batch_backpropagate_with_reuse(int current_latent_state_index, float discount_factor, list value_prefixs, list values, list policies,
                         MinMaxStatsList min_max_stats_lst, ResultsWrapper results, list to_play_batch, list no_inference_lst, list reuse_lst, list reuse_value_lst):
    cdef int i
    cdef vector[float] cvalue_prefixs = value_prefixs
    cdef vector[float] cvalues = values
    cdef vector[vector[float]] cpolicies = policies
    cdef vector[float] creuse_value_lst = reuse_value_lst
 
    cbatch_backpropagate_with_reuse(current_latent_state_index, discount_factor, cvalue_prefixs, cvalues, cpolicies,
                          min_max_stats_lst.cmin_max_stats_lst, results.cresults, to_play_batch, no_inference_lst, reuse_lst, creuse_value_lst)

def batch_traverse(Roots roots, int pb_c_base, float pb_c_init, float discount_factor, MinMaxStatsList min_max_stats_lst,
                   ResultsWrapper results, list virtual_to_play_batch, bint deterministic=False):
    if (results.cresults.root_offset < 0 or
            results.cresults.root_offset + results.cresults.num > min(roots.root_num, min_max_stats_lst.cmin_max_stats_lst.num)):
        raise ValueError("Search result slice exceeds the prepared roots")
    cbatch_traverse(roots.roots, pb_c_base, pb_c_init, discount_factor, min_max_stats_lst.cmin_max_stats_lst, results.cresults,
                    virtual_to_play_batch, deterministic)

    return results.cresults.latent_state_index_in_search_path, results.cresults.latent_state_index_in_batch, results.cresults.last_actions, results.cresults.virtual_to_play_batchs

def batch_traverse_with_reuse(Roots roots, int pb_c_base, float pb_c_init, float discount_factor, MinMaxStatsList min_max_stats_lst,
                   ResultsWrapper results, list virtual_to_play_batch, list true_action, list reuse_value):
    cbatch_traverse_with_reuse(roots.roots, pb_c_base, pb_c_init, discount_factor, min_max_stats_lst.cmin_max_stats_lst, results.cresults,
                    virtual_to_play_batch, true_action, reuse_value)

    return results.cresults.latent_state_index_in_search_path, results.cresults.latent_state_index_in_batch, results.cresults.last_actions, results.cresults.virtual_to_play_batchs
