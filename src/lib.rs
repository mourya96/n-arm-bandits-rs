use ndarray::Array1;
use ndarray_stats::QuantileExt;
use rand::{Rng, SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, Normal};

const SEED: u64 = 64;

pub struct NArmBandit {
    pub n_arms: u32,
    pub n_bandits: u32,
    pub n_steps: u32,
    pub q_star_a: Array1<f64>,
    pub rewards: Array1<f64>,
    pub optimal_action_count: Array1<u32>,
    pub rng: StdRng,
}

impl NArmBandit {
    pub fn new(n_arms: u32, n_bandits: u32, n_steps: u32) -> Self {
        let mut rng: StdRng = SeedableRng::seed_from_u64(SEED);
        let normal_distribution = match Normal::new(0.0, 1.0) {
            Ok(dist) => dist,
            Err(e) => {
                eprint!("Failed to create normal distribution: {}", e);
                std::process::exit(1);
            }
        };

        let q_star_a: Vec<f64> = (0..n_arms)
            .map(|_| normal_distribution.sample(&mut rng))
            .collect();
        let q_star_a = Array1::from(q_star_a);
        let rewards: Array1<f64> = Array1::zeros(n_steps as usize);
        let optimal_action_count: Array1<u32> = Array1::zeros(n_steps as usize);

        Self {
            n_arms,
            n_bandits,
            n_steps,
            q_star_a,
            rewards,
            optimal_action_count,
            rng,
        }
    }

    pub fn get_reward(&mut self, i: usize) -> f64 {
        let normal_distribution = match Normal::new(self.q_star_a[i], 1.0) {
            Ok(dist) => dist,
            Err(e) => {
                eprint!("Failed to get reward: {}", e);
                std::process::exit(1);
            }
        };
        normal_distribution.sample(&mut self.rng)
    }

    pub fn epsilon_greedy(&mut self, epsilon: f64) {
        for _ in 0..self.n_bandits {
            let mut q_a: Array1<f64> = Array1::zeros(self.n_arms as usize);
            let mut a_count: Array1<u32> = Array1::zeros(self.n_arms as usize);

            for step in 0..self.n_steps {
                let random_value: f64 =
                    self.rng.sample(match rand_distr::Uniform::new(0.0, 1.0){
                        Ok(dist) => dist,
                        Err(e) => {
                            eprint!("Failed to sample random value from uniform distribution for epsilon: {}", e);
                            std::process::exit(1);
                        }
                    });
                let action: usize;
                if random_value <= epsilon {
                    action = self.rng.random_range(0..self.n_arms) as usize;
                } else {
                    action = q_a.argmax().unwrap_or(0) as usize;
                }
                let reward = self.get_reward(action);
                a_count[action] += 1;
                let alpha = 1.0 / a_count[action] as f64;
                q_a[action] += alpha * (reward - q_a[action]);
                self.rewards[step as usize] += reward;
                if action == self.q_star_a.argmax().unwrap_or(0) as usize {
                    self.optimal_action_count[step as usize] += 1;
                }
            }
        }
    }

    pub fn upper_confidence_bound(&mut self, c: f64) {
        for _ in 0..self.n_bandits {
            let mut q_a: Array1<f64> = Array1::zeros(self.n_arms as usize);
            let mut a_count: Array1<u32> = Array1::zeros(self.n_arms as usize);
            let mut confidence_bounds: Array1<f64> = Array1::zeros(self.n_arms as usize);
            for step in 0..self.n_steps {
                let action = (&q_a + &confidence_bounds).argmax().unwrap_or(0) as usize;
                let reward = self.get_reward(action);
                a_count[action] += 1;
                let alpha = 1.0 / a_count[action] as f64;
                q_a[action] += alpha * (reward - q_a[action]);
                self.rewards[step as usize] += reward;
                for arm in 0..self.n_arms {
                    confidence_bounds[arm as usize] = c * f64::sqrt(f64::ln(step as f64 + 1.0) / (a_count[arm as usize] as f64 + 1e-5));
                }
                if action == self.q_star_a.argmax().unwrap_or(0) as usize {
                    self.optimal_action_count[step as usize] += 1;
                }
            }
        }
    }
    pub fn get_avg_rewards(&self) -> Array1<f64> {
        &self.rewards / (self.n_bandits as f64)
    }

    pub fn get_optimal_action_percent(&self) -> Array1<f64> {
        let optimal_action_percent: Array1<f64> = self
            .optimal_action_count
            .mapv(|x| (x as f64) * 100.0 / (self.n_bandits as f64));
        optimal_action_percent
    }
}
