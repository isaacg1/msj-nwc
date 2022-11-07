#![feature(is_sorted)]
use rulinalg::matrix::Matrix;
use rulinalg::vector::Vector;

use std::collections::HashMap;

fn gen_states(prefix: &Vec<usize>, k: usize, server_needs: &Vec<usize>) -> Vec<Vec<usize>> {
    let sum: usize = prefix.iter().sum();
    if sum >= k {
        return vec![prefix.clone()];
    }
    let mut out = vec![];
    for &need in server_needs {
        let mut new_prefix = prefix.clone();
        new_prefix.push(need);
        let results = gen_states(&new_prefix, k, server_needs);
        out.extend(results)
    }
    out
}

fn dedup(states: Vec<Vec<usize>>, k: usize) -> Vec<Vec<usize>> {
    states
        .into_iter()
        .filter(|state| {
            let sum: usize = state.iter().sum();
            assert!(sum >= k);
            if sum == k {
                state.is_sorted()
            } else {
                state[..state.len() - 1].is_sorted()
            }
        })
        .collect()
}

fn transitions(
    states: Vec<Vec<usize>>,
    k: usize,
    server_needs: Vec<usize>,
    mus: Vec<f64>,
    ps: Vec<f64>,
) -> HashMap<Vec<usize>, Vec<(Vec<usize>, f64)>> {
    let mut out = HashMap::new();
    let mut need_to_index = HashMap::new();
    for (i, need) in server_needs.iter().enumerate() {
        need_to_index.insert(need, i);
    }
    for state in &states {
        let sum: usize = state.iter().sum();
        let num_service = if sum == k {
            state.len()
        } else {
            state.len() - 1
        };
        for i in 0..num_service {
            let mut comp_state = state.clone();
            let comp_job = comp_state.remove(i);
            let new_states = gen_states(&comp_state, k, &server_needs);
            let mut transes: HashMap<Vec<usize>, f64> = HashMap::new();
            for mut new_state in new_states {
                let new_sum: usize = new_state.iter().sum();
                let new_num_service = if new_sum == k {
                    new_state.len()
                } else {
                    new_state.len() - 1
                };
                new_state[..new_num_service].sort();
                let mut prob = mus[need_to_index[&comp_job]];
                for need in &new_state[comp_state.len()..] {
                    prob *= ps[need_to_index[need]];
                }
                *transes.entry(new_state).or_insert(0.0) += prob;
            }
            let flat_transes = transes.iter().map(|(a, b)| ((*a).clone(), *b)).collect();
            out.insert(state.clone(), flat_transes);
        }
    }
    out
}

fn main() {
    let mus = vec![1.0, 2.0, 3.0];
    let ps = vec![1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0];
    let k = 3;
    let server_needs = vec![1, 2, 3];
    let states = dedup(gen_states(&vec![], k, &server_needs), k);
    let trans = transitions(states, k, server_needs, mus, ps);
    let mut states_to_index: HashMap<Vec<usize>, usize> = HashMap::new();
    for (i, state) in trans.keys().enumerate() {
        states_to_index.insert(state.clone(), i);
    }
    let mut trans_vec = vec![0.0; states_to_index.len().pow(2)];
    for (src, dsts) in &trans {
        let col = states_to_index[src];
        for (dst, rate) in dsts {
            println!("{:?} -> {:?} at {}", src, dst, rate);
            let row = states_to_index[dst];
            let index = row * states_to_index.len() + col;
            trans_vec[index] = *rate;
        }
    }
    println!("{:?}", trans_vec);
    let trans_mat = Matrix::new(states_to_index.len(), states_to_index.len(), trans_vec);
    let mut work = trans_mat - Matrix::identity(states_to_index.len());
    for _ in 0..10 {
        work = (&work) * (&work);
    }
    println!("{:?}", work);
    let start = Vector::new(vec![1.0/states_to_index.len() as f64; states_to_index.len()]);
    let end = work * start;
    println!("{:?}", end);
}
