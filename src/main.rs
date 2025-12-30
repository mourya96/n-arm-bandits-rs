use n_arm_bandits::NArmBandit;
use polars::prelude::*;
use plotly::{Plot, Scatter};
use plotly::common::Mode;

fn main() {
    let n_arms: u32 = 10;
    let n_bandits: u32 = 2000;
    let n_steps: u32 = 1000;
    let epsilons: Vec<f64> = vec![0.0, 0.01, 0.1];
    let mut avg_rewards: Vec<Column> = Vec::new();
    let mut optimal_action_percent: Vec<Column> = Vec::new();
    for epsilon in epsilons {
        let mut n_arm_bandits = NArmBandit::new(n_arms, n_bandits, n_steps);
        n_arm_bandits.epsilon_greedy(epsilon);
        avg_rewards.push(
            Column::new(
                format!("epsilon_{}", epsilon).into(),
                n_arm_bandits.get_avg_rewards().to_vec()
            ));
        optimal_action_percent.push(
            Column::new(format!("epsilon_{}", epsilon).into(),
            n_arm_bandits.get_optimal_action_percent().to_vec()
        ));
    }

    let mut n_arm_bandits_ucb = NArmBandit::new(n_arms, n_bandits, n_steps);
    n_arm_bandits_ucb.upper_confidence_bound(2.0);
    avg_rewards.push(
        Column::new(
            format!("ucb_2").into(),
            n_arm_bandits_ucb.get_avg_rewards().to_vec()
        ));
    optimal_action_percent.push(
        Column::new(format!("ucb_2").into(),
        n_arm_bandits_ucb.get_optimal_action_percent().to_vec()
    ));

    let avg_rewards_df: DataFrame = match DataFrame::new(avg_rewards){
        Ok(df) => df,
        Err(e) => {
            eprint!("Failed to create DataFrame for avg rewards: {}", e);
            std::process::exit(1);
        }
    };
    let optimal_action_percent_df: DataFrame = match DataFrame::new(optimal_action_percent) {
        Ok(df) => df,
        Err(e) => {
            eprint!("Failed to create DataFrame for optimal action percent: {}", e);
            std::process::exit(1);
        }
    };

    
    let steps: Vec<u32> = (1..=n_steps).collect();
    let mut plot = Plot::new();
    for column in avg_rewards_df.get_columns() {
        let trace = Scatter::new(steps.clone(), column.f64().unwrap().to_vec())
            .name(column.name())
            .mode(Mode::Lines);

        plot.add_trace(trace);
    }
    plot.write_html("avg_rewards.html");


    let mut plot = Plot::new();
    for column in optimal_action_percent_df.get_columns() {
        let trace = Scatter::new(steps.clone(), column.f64().unwrap().to_vec())
            .name(column.name())
            .mode(Mode::Lines);

        plot.add_trace(trace);
    }
    plot.write_html("optimal_action_percent.html");
}
