import os
import random


def get_dataset_indices(success_episodes_idx_list, fail_episodes_idx_list,
                        num_train_success, num_train_fail, num_test_success, num_test_fail,
                        test_exclude_indices=None,
                        fixed_test_success_idx_list=None, fixed_test_fail_idx_list=None):
    """Sample train/test indices from success/fail episode pools.

    When fixed_test_*_idx_list are provided, the test set is reused from a previous larger dataset
    and train indices are subsampled from the provided success/fail lists (which should be the
    previous larger dataset's train indices).

    Args:
        success_episodes_idx_list: pool of success episode indices to sample from.
            When subsampling (fixed test), this should be the previous larger dataset's train success indices.
        fail_episodes_idx_list: pool of fail episode indices to sample from.
            When subsampling (fixed test), this should be the previous larger dataset's train fail indices.
        num_train_success: number of success episodes for the train set.
        num_train_fail: number of fail episodes for the train set.
        num_test_success: number of success episodes for the test set.
        num_test_fail: number of fail episodes for the test set.
        test_exclude_indices: indices to exclude from test set sampling (only used when not fixing test).
        fixed_test_success_idx_list: fixed test success indices from a previous dataset (enables subsampling mode).
        fixed_test_fail_idx_list: fixed test fail indices from a previous dataset (enables subsampling mode).

    Returns:
        dict with keys: train_success_idx_list, train_fail_idx_list, test_success_idx_list, test_fail_idx_list
    """
    fix_test_dataset = fixed_test_success_idx_list is not None and fixed_test_fail_idx_list is not None

    num_success_episodes = len(success_episodes_idx_list)
    num_fail_episodes = len(fail_episodes_idx_list)

    if not fix_test_dataset:
        # apply exclusions for test set sampling
        exclude_set = set(test_exclude_indices) if test_exclude_indices else set()
        test_success_pool = [i for i in success_episodes_idx_list if i not in exclude_set]
        test_fail_pool = [i for i in fail_episodes_idx_list if i not in exclude_set]

        # check if we have enough samples
        assert num_train_success + num_test_success <= num_success_episodes, 'not enough success episodes'
        assert num_train_fail + num_test_fail <= num_fail_episodes, 'not enough fail episodes'
        assert num_test_success <= len(test_success_pool), 'not enough success episodes after exclusions'
        assert num_test_fail <= len(test_fail_pool), 'not enough fail episodes after exclusions'

        # sample test dataset first
        test_success_idx_list = random.sample(test_success_pool, num_test_success)
        test_fail_idx_list = random.sample(test_fail_pool, num_test_fail)

        # sample train dataset from remaining episodes
        train_success_idx_list = random.sample(list(set(success_episodes_idx_list) - set(test_success_idx_list)), num_train_success)
        train_fail_idx_list = random.sample(list(set(fail_episodes_idx_list) - set(test_fail_idx_list)), num_train_fail)
    else:
        # reuse fixed test indices
        test_success_idx_list = fixed_test_success_idx_list
        test_fail_idx_list = fixed_test_fail_idx_list

        # check if we have enough samples for the train dataset
        assert num_train_success <= num_success_episodes, 'not enough success episodes'
        assert num_train_fail <= num_fail_episodes, 'not enough fail episodes'

        # subsample train from the provided pool (previous larger dataset's train indices)
        train_success_idx_list = random.sample(success_episodes_idx_list, num_train_success)
        train_fail_idx_list = random.sample(fail_episodes_idx_list, num_train_fail)

    # check test and train intersection
    success_idx_intersection = set(test_success_idx_list) & set(train_success_idx_list)
    fail_idx_intersection = set(test_fail_idx_list) & set(train_fail_idx_list)
    assert not success_idx_intersection and not fail_idx_intersection, 'intersection occurs between train and test dataset.'

    return {
        'train_success_idx_list': sorted(train_success_idx_list),
        'train_fail_idx_list': sorted(train_fail_idx_list),
        'test_success_idx_list': sorted(test_success_idx_list),
        'test_fail_idx_list': sorted(test_fail_idx_list)
    }


def verify_subsampling(larger_list, smaller_list):
    """Verify that smaller_list is a subset of larger_list.

    Args:
        larger_list: list of indices from the larger dataset.
        smaller_list: list of indices from the smaller dataset.
    """
    larger_set = set(larger_list)
    smaller_set = set(smaller_list)
    assert smaller_set.issubset(larger_set), \
        f'smaller list is NOT a subset of larger. Extra indices: {smaller_set - larger_set}'
    print('Smaller list is a subset of larger. Check Passed')