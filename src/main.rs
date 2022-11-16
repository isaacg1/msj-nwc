#![feature(is_sorted)]
extern crate nalgebra as na;
use na::DMatrix;

use rand::prelude::*;
use rand::distributions::WeightedIndex;
use rand_distr::Exp;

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
        let mut transes: HashMap<Vec<usize>, f64> = HashMap::new();
        for i in 0..num_service {
            let mut comp_state = state.clone();
            let comp_job = comp_state.remove(i);
            let new_states = gen_states(&comp_state, k, &server_needs);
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
        }
        let flat_transes = transes.iter().map(|(a, b)| ((*a).clone(), *b)).collect();
        out.insert(state.clone(), flat_transes);
    }
    out
}

fn theory(mus: &Vec<f64>, ps: &Vec<f64>, k: usize, server_needs: &Vec<usize>) -> (f64, f64) {
    let states = dedup(gen_states(&vec![], k, server_needs), k);
    let trans = transitions(states, k, server_needs.clone(), mus.clone(), ps.clone());
    let mut states_to_index: HashMap<Vec<usize>, usize> = HashMap::new();
    let mut keys: Vec<Vec<usize>> = trans.keys().cloned().collect();
    keys.sort();
    for (i, state) in keys.iter().enumerate() {
        states_to_index.insert(state.clone(), i);
    }
    let num_states = states_to_index.len();
    let mut trans_mat: DMatrix<f64> = DMatrix::zeros(num_states, num_states);
    for (src, dsts) in &trans {
        let col = states_to_index[src];
        for (dst, rate) in dsts {
            // println!("{:?} -> {:?} at {}", src, dst, rate);
            let row = states_to_index[dst];
            trans_mat[(row, col)] = *rate;
        }
    }
    let mut prob_mat: DMatrix<f64> = DMatrix::zeros(num_states, num_states);
    for col in 0..num_states {
        let mut sum = 0.0;
        for row in 0..num_states {
            sum += trans_mat[(row, col)];
        }
        for row in 0..num_states {
            prob_mat[(row, col)] = trans_mat[(row, col)] / sum;
        }
    }
    // println!("{:?}", keys);
    let mut work = prob_mat.clone();
    for _ in 0..10 {
        work = &work * &work;
    }
    let mut to_decomp = &prob_mat - DMatrix::identity(num_states, num_states);
    to_decomp.fill_row(num_states - 1, 1.0);
    let decomp = to_decomp.lu();
    let mut target = DMatrix::zeros(num_states, 1);
    target[(num_states - 1, 0)] = 1.0;
    let emb_steady = decomp.solve(&target).expect("Solve failed");
    // println!("Emb steady: {:?}", emb_steady.as_slice());
    let speeds = trans_mat.row_sum_tr();
    let speeds_mat = DMatrix::from_diagonal(&speeds);
    // println!("Speeds: {:?}", speeds.as_slice());
    let mut to_decomp_cont = &trans_mat - &speeds_mat;
    to_decomp_cont.fill_row(num_states - 1, 1.0);
    let decomp_cont = to_decomp_cont.lu();
    let cont_steady = decomp_cont.solve(&target).expect("Solve failed cont");
    // println!("Cont steady: {:?}", cont_steady.as_slice());
    let rbar = speeds.dot(&cont_steady);
    // println!("rbar: {}", rbar);
    let mut g_target = DMatrix::zeros(num_states, 1);
    for i in 0..num_states {
        g_target[(i, 0)] = rbar / speeds[(i, 0)] - 1.0;
    }
    g_target[(num_states - 1, 0)] = 0.0;
    let mut to_decomp_g = &prob_mat - DMatrix::identity(num_states, num_states);
    for i in 0..num_states {
        to_decomp_g[(num_states - 1, i)] = cont_steady[(i, 0)];
    }
    // println!("to_decomp_g: {:?}", to_decomp_g);
    // println!("g_target: {:?}", g_target.as_slice());
    let decomp_g = to_decomp_g.lu();
    let g_val = decomp_g.solve(&g_target).expect("G solve failed");
    // println!("g_val: {:?}", g_val.as_slice());
    let num = 1.0 + g_val.dot(&emb_steady);
    // println!("Numerator: {}", num);
    (rbar, num)
}
fn sim(
    mus: &Vec<f64>,
    ps: &Vec<f64>,
    k: usize,
    server_needs: &Vec<usize>,
    rbar: f64,
    rho: f64,
    num_jobs: usize,
    seed: u64,
) -> f64 {
    let lambda = rbar * rho;
    let mut rng = StdRng::seed_from_u64(seed);
    let mut num_arrivals = 0;
    let mut total_number = 0;
    // Holds indices
    let mut front = vec![];
    let mut num_queue = 0;
    let prob_dist = WeightedIndex::new(ps).expect("Probs");
    while num_arrivals < num_jobs {
        let servers_front: usize = front.iter().map(|&i| server_needs[i]).sum();
        if servers_front > k {
            assert!(servers_front - server_needs[front[front.len()-1]] <= k);
        }
        let num_service = if servers_front > k {
            front.len() - 1
        } else {
            front.len()
        };
        let rate: f64 = front.iter().take(num_service).map(|&i| mus[i]).sum::<f64>() + lambda;
        let event_duration = Exp::new(rate).expect("valid").sample(&mut rng);
        let mut cutoff = rng.gen_range(0.0..event_duration);
        let mut index = num_service;
        for i in 0..num_service {
            cutoff -= mus[i];
            if cutoff <= 0.0 {
                index = i;
                break;
            }
        }
        if index < num_service {
            front.remove(index);
        } else {
            num_arrivals += 1;
            total_number += front.len() + num_queue;
            num_queue += 1;
        }
        let mut servers_front: usize = front.iter().map(|&i| server_needs[i]).sum();
        while servers_front < k && num_queue > 0 {
            num_queue -= 1;
            let index = prob_dist.sample(&mut rng);
            servers_front += server_needs[index];
            front.push(index);
        }
    }
    total_number as f64 / num_jobs as f64
}

fn main() {
    let scenario = 1;
    let (mus, ps, k, server_needs) = match scenario {
        0 => (vec![1.0, 2.0], vec![0.5, 0.5], 2, vec![1, 2]),
        1 => (vec![1.0, 10.0], vec![0.5, 0.5], 2, vec![1, 2]),
        2 => (vec![1.0, 2.0], vec![0.5, 0.5], 3, vec![1, 3]),
        _ => unimplemented!(),
    };
    println!(
        "scenario {} mus {:?} ps {:?} k {} server_needs {:?}",
        scenario, mus, ps, k, server_needs
    );
    let (rbar, num) = theory(&mus, &ps, k, &server_needs);
    println!("{}, {}", rbar, num);
    let rho = 0.9;
    let num_jobs = 10_000_000;
    let seed = 0;
    let pred = num / (1.0 - rho);
    println!("rho {} num_jobs {} seed {} pred {}", rho, num_jobs, seed, pred);
    let mean_number = sim(&mus, &ps, k, &server_needs, rbar, rho, num_jobs, seed);
    println!("E[Q] {} pred {}", mean_number, pred);
}
