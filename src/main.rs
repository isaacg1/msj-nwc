#![feature(is_sorted)]
extern crate nalgebra as na;
use na::DMatrix;

use rand::distributions::WeightedIndex;
use rand::prelude::*;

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

fn theory(
    mus: &Vec<f64>,
    ps: &Vec<f64>,
    k: usize,
    server_needs: &Vec<usize>,
    debug: bool,
) -> (f64, f64) {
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
            if debug {
                println!("{:?} -> {:?} at {}", src, dst, rate);
            }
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
    if debug {
        println!("{:?}", keys);
        println!("{:?}", prob_mat);
    }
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
    if debug {
        println!("Emb steady: {:?}", emb_steady.as_slice());
    }
    let speeds = trans_mat.row_sum_tr();
    let speeds_mat = DMatrix::from_diagonal(&speeds);
    if debug {
        println!("Speeds: {:?}", speeds.as_slice());
    }
    let mut to_decomp_cont = &trans_mat - &speeds_mat;
    to_decomp_cont.fill_row(num_states - 1, 1.0);
    let decomp_cont = to_decomp_cont.lu();
    let cont_steady = decomp_cont.solve(&target).expect("Solve failed cont");
    if debug {
        println!("Cont steady: {:?}", cont_steady.as_slice());
    }
    let rbar = speeds.dot(&cont_steady);
    if debug {
        println!("rbar: {}", rbar);
    }
    let mut g_target = DMatrix::zeros(num_states, 1);
    // Negate to change side of equation
    for i in 0..num_states {
        g_target[(i, 0)] = rbar / speeds[(i, 0)] - 1.0;
    }
    g_target[(num_states - 1, 0)] = 0.0;
    // Transpose means it's a sum over g(y'), where y' is the next state.
    // This is in contrast to the steady state calcualtion, where we sum over the previous state.
    let mut to_decomp_g = &prob_mat.transpose() - DMatrix::identity(num_states, num_states);
    for i in 0..num_states {
        to_decomp_g[(num_states - 1, i)] = cont_steady[(i, 0)];
    }
    if debug {
        println!("to_decomp_g: {:?}", to_decomp_g);
    }
    if debug {
        println!("g_target: {:?}", g_target.as_slice());
    }
    let decomp_g = to_decomp_g.lu();
    let g_val = decomp_g.solve(&g_target).expect("G solve failed");
    if debug {
        println!("g_val: {:?}", g_val.as_slice());
    }
    let num = 1.0 + g_val.dot(&emb_steady);
    if debug {
        println!("Numerator: {}", num);
    }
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
    let debug = false;
    while num_arrivals < num_jobs {
        if debug {
            dbg!(num_arrivals, &front, num_queue);
            std::io::stdin()
                .read_line(&mut String::new())
                .expect("pause");
        }
        let servers_front: usize = front.iter().map(|&job_class| server_needs[job_class]).sum();
        if servers_front > k {
            assert!(servers_front - server_needs[front[front.len() - 1]] <= k);
        }
        let num_service = if servers_front > k {
            front.len() - 1
        } else {
            front.len()
        };
        let rate: f64 = front
            .iter()
            .take(num_service)
            .map(|&job_class| mus[job_class])
            .sum::<f64>()
            + lambda;
        let cutoff = rng.gen_range(0.0..rate);
        let mut work = cutoff;
        let mut index = num_service;
        for (i, &job_class) in front.iter().take(num_service).enumerate() {
            work -= mus[job_class];
            if work <= 0.0 {
                index = i;
                break;
            }
        }
        if debug {
            let rates: Vec<f64> = front.iter().take(num_service).map(|&i| mus[i]).collect();
            dbg!(rate, cutoff, index, rates);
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
    if false {
        //for (scenario, p1) in vec![(7, 0.42), (8, 0.1)] {
        for scenario in vec![11] {
            let p1 = 0.0;
            let (mus, ps, k, server_needs) = match scenario {
                0 => (vec![1.0, 2.0], vec![0.5, 0.5], 2, vec![1, 2]),
                1 => (vec![1.0, 10.0], vec![0.5, 0.5], 2, vec![1, 2]),
                2 => (vec![1.0, 2.0], vec![0.5, 0.5], 3, vec![1, 3]),
                3 => (vec![1.0, 1.0], vec![0.5, 0.5], 2, vec![1, 2]),
                4 => (vec![1.0, 0.6], vec![2.0 / 3.0, 1.0 / 3.0], 2, vec![1, 2]),
                5 => (vec![2.0, 1.0], vec![0.9, 0.1], 10, vec![1, 10]),
                6 => (
                    vec![1.0 / 3.0, 2.0 / 3.0, 1.0],
                    vec![1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
                    3,
                    vec![1, 2, 3],
                ),
                7 => (vec![1.0 / 4.0, 1.0], vec![p1, 1.0 - p1], 4, vec![1, 4]),
                8 => (vec![1.0 / 10.0, 1.0], vec![p1, 1.0 - p1], 10, vec![1, 10]),
                9 => (
                    vec![1.0, 1.0 / 2.0],
                    vec![1.0 / 2.0, 1.0 / 2.0],
                    20,
                    vec![1, 20],
                ),
                10 => (
                    vec![1.0, 1.0 / 2.0],
                    vec![1.0 / 2.0, 1.0 / 2.0],
                    4,
                    vec![1, 2],
                ),
                11 => (
                    vec![1.0 / 2.0, 1.0],
                    vec![1.0 / 2.0, 1.0 / 2.0],
                    4,
                    vec![1, 4],
                ),
                _ => unimplemented!(),
            };
            println!(
                "scenario {} mus {:?} ps {:?} k {} server_needs {:?}",
                scenario, mus, ps, k, server_needs
            );
            //print!("{} {}: ", scenario, p1);
            let debug = false;
            let (rbar, num) = theory(&mus, &ps, k, &server_needs, debug);
            println!("l^*: {}, D(Y^d)+1: {}", rbar, num);
            //return;
            let num_jobs = 10_000_000;
            let seed = 0;
            println!("seed {}", seed);
            println!("rho=l/l^*;E[N]=l E[T]; num_jobs");
            for rho in vec![
                0.01, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.83, 0.87, 0.9, 0.92, 0.94,
                0.95, 0.96, 0.97, 0.98, 0.985, 0.99, // 0.993, 0.997,
            ] {
                let num_jobs = (num_jobs as f64 / (1.0 - rho)) as usize;
                let mean_number = sim(&mus, &ps, k, &server_needs, rbar, rho, num_jobs, seed);
                println!("{};{};{}", rho, mean_number, num_jobs);
            }
        }
    } else {
        //let mus = vec![1.0 / 5.0, 1.0];
        let ps = vec![0.5, 0.5];
        let k = 5;
        let server_needs = vec![1, 5];
        println!("ps {:?} k {} server_needs {:?}", ps, k, server_needs);
        let num_jobs = 100_000_000;
        let rho = 0.8;
        let seed = 0;
        println!("rho={}; seed={}", rho, seed);
        println!("mu1/mu2;Delta;E[T];E[T] pred");
        for mu_exp in 0..=100 {
            let mu1 = 0.01 * 10000.0f64.powf(mu_exp as f64/100.0);
            let mus = vec![mu1, 1.0];
            let (rbar, num) = theory(&mus, &ps, k, &server_needs, false);
            let delta = num - 1.0;
            let mean_number = sim(&mus, &ps, k, &server_needs, rbar, rho, num_jobs, seed);
            println!("{};{};{};{}", mu1, delta, mean_number/rbar, 1.0/rbar * num/(1.0-rho));
        }
    }
}
