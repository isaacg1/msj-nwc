//#![feature(is_sorted)]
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

fn is_sorted(state: &[usize]) -> bool {
    state.windows(2).all(|pair| pair[0] <= pair[1])
}

fn dedup(states: Vec<Vec<usize>>, k: usize) -> Vec<Vec<usize>> {
    states
        .into_iter()
        .filter(|state| {
            let sum: usize = state.iter().sum();
            assert!(sum >= k);
            if sum == k {
                is_sorted(state)
            } else {
                is_sorted(&state[..state.len() - 1])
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
    let num = g_val.dot(&emb_steady);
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
fn sim_one_and_n(
    mu_1: f64,
    mu_n: f64,
    pn: f64,
    n: usize,
    mu: f64,
    rho: f64,
    num_jobs: usize,
    seed: u64,
) -> f64 {
    let lambda = mu * rho;
    let mut rng = StdRng::seed_from_u64(seed);
    let mut num_arrivals = 0;
    let mut total_number = 0;
    // Holds indices
    // Some means a n-server is present, None means it's note.
    let mut front = (0, 0);
    let mut num_queue = 0;
    let debug = false;
    while num_arrivals < num_jobs {
        if debug {
            dbg!(num_arrivals, &front, num_queue);
            std::io::stdin()
                .read_line(&mut String::new())
                .expect("pause");
        }
        let instant_mu = if front.0 > 0 {
            front.0 as f64 * mu_1
        } else if front.1 > 0 {
            assert!(front.1 == 1);
            mu_n
        } else {
            0.0
        };
        let comp_cutoff = instant_mu / (instant_mu + lambda);
        if rng.gen::<f64>() < comp_cutoff {
            front = match front {
                (0, 1) => (0, 0),
                (i, x) => (i - 1, x),
            };
        } else {
            num_arrivals += 1;
            total_number += front.0 + front.1 + num_queue;
            num_queue += 1;
        }
        while num_queue > 0 && front.0 < n && front.1 == 0 {
            if rng.gen::<f64>() < pn {
                front.1 += 1;
            } else {
                front.0 += 1;
            }
            num_queue -= 1;
        }
    }
    total_number as f64 / num_jobs as f64
}

fn calc_one_and_n(mu_1: f64, mu_n: f64, p_n: f64, n: usize) -> (f64, f64) {
    let p_1 = 1.0 - p_n;
    let p1_to_n = p_1.powi(n as i32);
    let summation: f64 = (1..n).map(|b| p_1.powi(b as i32) / (b as f64 * mu_1)).sum();
    let cycle = 1.0 / mu_n + 1.0 / (n as f64 * mu_1) * p1_to_n / p_n + summation;
    let mu = 1.0 / (p_n * cycle);
    // Generate H table
    let harmonic: Vec<f64> = (0..n)
        .scan(0.0, |acc, i| {
            if i > 0 {
                *acc += 1.0 / (i as f64);
            }
            Some(*acc)
        })
        .collect();
    let delta_term1 = p1_to_n
        * (1.0 - mu / (n as f64 * mu_1))
        * (n as f64 - 1.0 + 1.0 / p_n - mu / mu_1 * harmonic[n - 1] - mu / (n as f64 * p_n * mu_1));
    let delta_summation: f64 = (1..n)
        .map(|i| {
            p_1.powi(i as i32)
                * p_n
                * (1.0 - mu / (i as f64 * mu_1))
                * (i as f64 - mu / mu_1 * harmonic[i])
        })
        .sum();
    let delta = delta_term1 + delta_summation;
    (mu, delta)
}

fn calc_one_and_nod(mu_1: f64, mu_nod: f64, p_nod: f64, n: usize, d: usize) -> f64 {
    assert!(n % d == 0);
    let p1 = 1.0 - p_nod;
    let n_big = n / d;
    // Unnormalized stationary probabiliites.
    // Index i is the state probability for the service state with i small jobs in service.
    // Note that this is also the state probability for the arrival state with i small jobs in service,
    // except in the case where i is one less than a multiple of d.
    let mut unnorm_service = vec![];
    let mut unnorm_arrive = vec![];
    unnorm_service.push(1.0);
    unnorm_arrive.push(1.0);
    for i in 1..=n {
        let nod_jobs_service = (n - i) / n_big;
        let i_service = unnorm_arrive[i - 1] * p1
            / (i as f64 * mu_1 / (i as f64 * mu_1 + nod_jobs_service as f64 * mu_nod));
        unnorm_service.push(i_service);
        let i_arrive = if i % n_big == 0 {
            i_service * nod_jobs_service as f64 * mu_nod
                / (i as f64 * mu_1 + nod_jobs_service as f64 * mu_nod)
        } else if i % n_big == n_big - 1 {
            i_service / p_nod
        } else {
            i_service
        };
        unnorm_arrive.push(i_arrive);
    }
    //println!("unnorm_service {unnorm_service:?}");
    //println!("unnorm_arrive {unnorm_arrive:?}");
    let unnorm_time_average: Vec<f64> = unnorm_service
        .iter()
        .enumerate()
        .map(|(i, us)| {
            let nod_jobs_service = (n - i) / n_big;
            us / (i as f64 * mu_1 as f64 + nod_jobs_service as f64 * mu_nod as f64)
        })
        .collect();
    let norm_time_average: f64 = unnorm_time_average.iter().sum();
    let time_average: Vec<f64> = unnorm_time_average
        .iter()
        .map(|us| us / norm_time_average)
        .collect();
    let mean_service_rate: f64 = time_average
        .iter()
        .enumerate()
        .map(|(i, ta)| {
            let nod_jobs_service = (n - i) / n_big;
            ta * (i as f64 * mu_1 as f64 + nod_jobs_service as f64 * mu_nod as f64)
        })
        .sum();
    mean_service_rate
}

// Before Oct 2025
fn calc_dont_sim() {
    //for (scenario, p1) in vec![(7, 0.42), (8, 0.1)] {
    for scenario in vec![12, 13, 14] {
        for alpha in vec![0.5, 1.0, 2.0] {
            println!("alpha: {}", alpha);
            println!("n;mu;r1mu;r3mu;delta;r1delta;r3delta");
            for n_exp_double in 2..=16 {
                let n = (10.0f64.powf(n_exp_double as f64 / 2.0)) as usize;
                let pn = 1.0 / (n as f64).powf(alpha);
                //let alpha = 3.0;
                //let pn = (n as f64).powf(-alpha);
                let (mus, ps, k, server_needs) = match scenario {
                    /*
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
                    */
                    12 => (vec![1.0, 1.0], vec![1.0 - pn, pn], n, vec![1, n]),
                    13 => (vec![10.0, 1.0], vec![1.0 - pn, pn], n, vec![1, n]),
                    14 => (vec![1.0, 10.0], vec![1.0 - pn, pn], n, vec![1, n]),
                    _ => unimplemented!(),
                };
                /*
                println!(
                    "scenario {} mus {:?} ps {:?} k {} server_needs {:?}",
                    scenario, mus, ps, k, server_needs
                );
                */
                //print!("{} {}: ", scenario, p1);
                let debug = false;
                let (mu, delta) = if server_needs == vec![1, k] {
                    calc_one_and_n(mus[0], mus[1], ps[1], k)
                } else {
                    theory(&mus, &ps, k, &server_needs, debug)
                };
                //println!("mu: {}, D(Y^d)+1: {}", mu, delta + 1.0);
                let r1mu = mus[0] / (pn * (1.0 / pn).ln());
                let r1delta = 1.0 / (2.0 * pn);
                let r3mu = n as f64 * mus[0];
                let r3delta = (n as f64).powf(2.0 - alpha) * (n as f64).ln().powi(2) / 2.0;
                println!(
                    "{};{};{};{};{};{};{}",
                    n, mu, r1mu, r3mu, delta, r1delta, r3delta
                );
                /*
                println!(
                    "R1/2 (p_n = W(1/n)): mu {}, delta+1 {}",
                    r1mu,
                    r1delta + 1.0
                );
                println!("R1/2 ratio: mu {}, delta {}", r1mu/mu, (r1delta + 1.0)/(delta + 1.0));
                if pn < 1.0 / n as f64 {
                    let alpha = - pn.ln()/(n as f64).ln();
                    println!(
                        "R3 (p_n = 1/n^a): mu {}, delta {}",
                        n as f64 * mus[0],
                        (n as f64).powf(2.0 - alpha) * (n as f64).ln().powi(2) / 2.0
                    )
                }
                */
                /*
                continue;
                let num_jobs = 10_000_000;
                let seed = 0;
                println!("seed {}", seed);
                println!("rho=l/l^*;E[N]=l E[T]; num_jobs");
                for rho in vec![
                    0.01, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.83, 0.87, 0.9, 0.92,
                    0.94, 0.95, 0.96, 0.97, 0.98, 0.985, 0.99, // 0.993, 0.997,
                ] {
                    let num_jobs = (num_jobs as f64 / (1.0 - rho)) as usize;
                    let mean_number = if server_needs == vec![1, k] {
                        sim_one_and_n(mus[0], mus[1], ps[1], k, mu, rho, num_jobs, seed)
                    } else {
                        sim(&mus, &ps, k, &server_needs, mu, rho, num_jobs, seed)
                    };
                    println!("{};{};{}", rho, mean_number, num_jobs);
                }
                */
            }
        }
    }
}

// Before Oct 2025
fn calc_and_sim() {
    //let mus = vec![1.0 / 5.0, 1.0];
    let ps = vec![0.9, 0.1];
    let k = 100;
    let server_needs = vec![1, 50];
    println!("ps {:?} k {} server_needs {:?}", ps, k, server_needs);
    let num_jobs = 1_000_000;
    let rho = 0.99;
    for seed in 0..10 {
        println!("rho={}; seed={}", rho, seed);
        println!("theory E[Q(1-rho)];E[Q];E[Q] pred");
        //for mu_exp in 0..=1 {
        //let mu1 = 0.01 * 10000.0f64.powf(mu_exp as f64 / 100.0);
        let mus = vec![1.0, 1.0];
        //let (rbar, num) = theory(&mus, &ps, k, &server_needs, seed==0);
        //let delta = num - 1.0;
        let rbar = 10.483120189954155;
        let mean_number = sim(&mus, &ps, k, &server_needs, rbar, rho, num_jobs, seed);
        println!("{}", mean_number,);
    }
}

// New in Oct 2025
fn vary_mix() {
    let n = 100_000;
    let alpha_width: f64 = 1.5;
    let alpha_count: i64 = 30;
    let server_needs = vec![1, n];
    let mus = vec![n as f64, 1.0];
    println!("n {n} server_needs {server_needs:?} mus {mus:?}");
    println!("alpha;mu;delta");
    for alpha_exp in -alpha_count..=alpha_count {
        let alpha = alpha_exp as f64 / alpha_count as f64 * alpha_width + 2.0;
        let pn = 1.0 / (n as f64).powf(alpha);
        let ps = vec![1.0 - pn, pn];
        let (mu, delta) = calc_one_and_n(mus[0], mus[1], ps[1], n);
        println!("{alpha}; {mu}; {delta}");
    }
}

fn general() {
    let n = 100;
    for mult in (2..=10).rev() {
        let n_big = mult * n / 10;
        let mus = vec![1.0, 1.0];
        let _p_big = 1.0 / n_big as f64;
        let ps = vec![0.9, 0.1];
        let ns = vec![1, n_big];
        let result = theory(&mus, &ps, n, &ns, false);
        println!(
            "n_big {} throughput {} scaled queue length {}",
            n_big, result.0, result.1
        );
    }
}

fn one_and_nod() {
    let n = 6;
    let d = 2;
    let result = calc_one_and_nod(1.0, 1.0, 0.1, n, d);
    println!("n {n} d {d} throughput {}", result);
}

fn sim_delta_nod() {
    let n = 100;
    let d = 2;
    let server_needs = vec![1, n / d];
    println!("n {} server_needs {:?}", n, server_needs);
    let num_jobs = 1_000_000;
    let seed = 0;
    for alpha in vec![1.0] {
        //0.5, 0.8, 1.0, 1.2, 1.5] {
        let pn = (n as f64).powf(-alpha);
        println!("alpha {alpha} pn {pn}");
        println!("rho;E[N];delta");
        let ps = vec![1.0 - pn, pn];
        for rho in vec![0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.97, 0.98, 0.99] {
            //println!("rho={}; seed={}", rho, seed);
            let mus = vec![1.0, 1.0];
            let throughput: f64 = calc_one_and_nod(mus[0], mus[1], ps[1], n, d);
            if d == 1 {
                let other_throughput = calc_one_and_n(mus[0], mus[1], ps[1], n).0;
                println!("throughput {throughput} other_throughput {other_throughput}");
                assert!((throughput - other_throughput).abs() < 1e-7);
            }
            //println!("throughput {}", throughput);
            let mean_number = sim(&mus, &ps, n, &server_needs, throughput, rho, num_jobs, seed);
            println!("{};{};{}", rho, mean_number, mean_number * (1.0 - rho));
        }
    }
}

fn constant_lambda_varying_alpha() {
    let n = 10;
    let server_needs = vec![1, n];
    let mus = vec![1.0, 1.0];
    let num_jobs = 1_000_000;
    let seed = 0;
    println!("n {n} server_needs {server_needs:?} mus {mus:?} num_jobs {num_jobs} seed {seed}");
    print!("alpha;");
    let lambda_fractions = vec![0.1, 0.15, 0.17, 0.2, 0.3, 0.4];
    for &lambda_fraction in &lambda_fractions {
        print!("{lambda_fraction};");
    }
    for alpha in vec![0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5] {
        for lambda_fraction in vec![0.1, 0.15, 0.17, 0.2, 0.3, 0.4] {
            let lambda = lambda_fraction * n as f64 * mus[0];
            println!("lambda {lambda}");
            println!("alpha;pn;E[N]");
            let pn = (n as f64).powf(-alpha);
            let ps = vec![1.0 - pn, pn];
            let mean_number = if mus.len() == 2 && mus[1] == n as f64 {
                sim_one_and_n(mus[0], mus[1], pn, n, 1.0, lambda, num_jobs, seed)
            } else {
                sim(&mus, &ps, n, &server_needs, 1.0, lambda, num_jobs, seed)
            };
            println!("{alpha};{pn};{mean_number}");
        }
    }
}

// Used in paper revision
fn constant_fraction_varying_alpha() {
    let n = 10;
    let d = 2;
    let settings = vec![
        (
            vec![1, n],
            vec![1.0, 1.0],
            vec![0.4, 0.45, 0.47, 0.5, 0.51, 0.52, 0.53, 0.55, 0.6],
            vec![0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3],
        ),
        (
            vec![1, n],
            vec![n as f64, 1.0],
            vec![0.4, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8],
            vec![
                1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0, 2.1, 2.2, 2.3, 2.4, 2.5,
                2.6, 2.7, 2.8, 2.9, 3.0,
            ],
        ),
        (
            vec![1, n / d],
            vec![1.0, 1.0],
            vec![0.7, 0.72, 0.74, 0.76, 0.77, 0.78, 0.79, 0.8, 0.82, 0.85],
            vec![
                0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.8,
                0.9, 1.0,
            ],
        ),
        (
            vec![1, n / d, n],
            vec![1.0, 1.0, 1.0],
            vec![
                0.5, 0.55, 0.56, 0.57, 0.58, 0.59, 0.6, 0.62, 0.65, 0.67, 0.7,
            ],
            vec![0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3],
        ),
    ];
    //let server_needs = vec![1, n];
    //let mus = vec![1.0, 1.0];
    let num_jobs = 100_000_000;
    let seed = 0;
    //let alphas = vec![0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0, 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8, 2.9, 3.0];
    //let fractions = vec![0.3, 0.4, 0.45, 0.5, 0.52, 0.53, 0.55, 0.6, 0.7, 0.8, 0.9];
    println!("n {n} d {d} num_jobs {num_jobs} seed {seed}");
    //println!("fraction {fraction}");
    //println!("alpha;pn;E[N]");
    for (server_needs, mus, fractions, alphas) in settings {
        println!("server_needs {server_needs:?} mus {mus:?}");
        print!("alpha;");
        for &fraction in &fractions {
            print!("{fraction};");
        }
        println!();
        for &alpha in &alphas {
            print!("{alpha};");
            for &fraction in &fractions {
                let pn = (n as f64).powf(-alpha);
                let ps = if mus.len() == 2 {
                    vec![1.0 - pn, pn]
                } else {
                    vec![1.0 - pn, pn / 2.0, pn / 2.0]
                };
                let mean_size: f64 = (0..server_needs.len())
                    .map(|i| ps[i] * server_needs[i] as f64 / mus[i])
                    .sum();
                let capacity = n as f64 / mean_size;
                let mean_number = if mus.len() == 2 && mus[1] == n as f64 {
                    sim_one_and_n(mus[0], mus[1], pn, n, fraction, capacity, num_jobs, seed)
                } else {
                    sim(
                        &mus,
                        &ps,
                        n,
                        &server_needs,
                        fraction,
                        capacity,
                        num_jobs,
                        seed,
                    )
                };
                print!("{mean_number};");
            }
            println!();
        }
    }
}

// Used in paper revision
fn revision_vary_mix() {
    for n in [100, 1000, 10_000, 100_000] {
        let alpha_count: i64 = 60;
        let server_needs = vec![1, n];
        let confs = [(0.5, 2.0, [1.0, 1.0]), (0.5, 3.5, [n as f64, 1.0])];
        for (alpha_min, alpha_max, mus) in confs {
            println!("n {n} server_needs {server_needs:?} mus {mus:?}");
            println!("alpha;mu;delta");
            for alpha_exp in 0..=alpha_count {
                let alpha =
                    alpha_exp as f64 / alpha_count as f64 * (alpha_max - alpha_min) + alpha_min;
                let pn = 1.0 / (n as f64).powf(alpha);
                let ps = vec![1.0 - pn, pn];
                let (mu, delta) = calc_one_and_n(mus[0], mus[1], ps[1], n);
                println!("{alpha}; {mu}; {delta}");
            }
        }
    }
}

// Used in paper revision
fn revision_one_and_nod() {
    for n in [100, 1000, 10_000, 100_000] {
        let alpha_count: i64 = 60;
        let d = 2;
        let mu_1 = 1.0;
        let mu_nod = 1.0;
        let alpha_min = 0.1;
        let alpha_max = 1.9;
        println!("n {n} d {d} mus {mu_1} {mu_nod} alpha_min {alpha_min} alpha_max {alpha_max} alpha_count {alpha_count}");
        println!("alpha;mu");
        for alpha_exp in 0..=alpha_count {
            let alpha = alpha_exp as f64 / alpha_count as f64 * (alpha_max - alpha_min) + alpha_min;
            let p_nod = 1.0 / (n as f64).powf(alpha);
            let result = calc_one_and_nod(mu_1, mu_nod, p_nod, n, d);
            println!("{alpha};{result}");
        }
    }
}

fn main() {
    let setting = 9;
    match setting {
        0 => calc_dont_sim(),
        1 => calc_and_sim(),
        2 => vary_mix(),
        3 => general(),
        4 => one_and_nod(),
        5 => sim_delta_nod(),
        6 => constant_lambda_varying_alpha(),
        7 => constant_fraction_varying_alpha(),
        8 => revision_vary_mix(),
        9 => revision_one_and_nod(),
        _ => unimplemented!(),
    }
}
