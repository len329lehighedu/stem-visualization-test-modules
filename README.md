# STEM visualization: test modules

Interactive teaching modules that the agents of Module Foundry built while the platform was being tested (December 2026). Each folder is one
module and runs on its own:

```bash
cd sindy
pip install -r requirements.txt
python3 flask_app.py
```

These are test results, not finished modules: some have small open points. They show what the agents make from a sentence or two.

| Module | What it teaches |
| --- | --- |
| [acid_base_titration](acid_base_titration/) | pH curves, equivalence points and indicators |
| [chemical_equilibrium](chemical_equilibrium/) | Le Chatelier's principle: predict the shift, then check it with the numbers |
| [compound_interest](compound_interest/) | Compound interest and inflation: a lump sum against monthly deposits |
| [decision_trees_and_forests](decision_trees_and_forests/) | A decision tree beside a random forest, and how overfitting happens |
| [dijkstra](dijkstra/) | The shortest path, step by step |
| [enzyme_kinetics](enzyme_kinetics/) | Michaelis-Menten: how Vmax and Km come out of noisy measurements, the Lineweaver-Burk line against a direct fit, and two kinds of inhibitor |
| [epidemic_sir](epidemic_sir/) | How an epidemic spreads, what R0 means, and what isolation and hospital beds change |
| [fourier_series](fourier_series/) | Square, triangle and sawtooth waves built from harmonics (its tabs are in Spanish) |
| [gaussian_process](gaussian_process/) | Gaussian process regression of a reaction rate: the uncertainty band, length scale and noise, and where to measure next |
| [gradient_descent](gradient_descent/) | Learning rates, momentum and three landscapes, step by step |
| [heat_equation_2d](heat_equation_2d/) | Hot spots on a metal plate, played over time |
| [house_prices_regression](house_prices_regression/) | Linear regression with ridge and lasso on house prices, with a CSV to download |
| [image_filters](image_filters/) | Draw on a 16x16 grid and see blur, sharpen and edge detection work |
| [k_means_clustering](k_means_clustering/) | k-means on your own CSV, with missing values |
| [k_nearest_neighbours](k_nearest_neighbours/) | How the decision boundary changes with k, and what overfitting looks like on test data |
| [loan_default_logistic_regression](loan_default_logistic_regression/) | Logistic regression when only one in ten does not pay back: the decision threshold, and why accuracy misleads |
| [medical_screening_tests](medical_screening_tests/) | What a positive test means: 1000 people as dots, and a quiz |
| [neural_network](neural_network/) | A small neural network learns a decision boundary, and overfits when it is too large |
| [ocm_compare_catalysts](ocm_compare_catalysts/) | Two catalysts side by side on real measurements, with a warning when they were tested under different conditions |
| [ocm_random_forest](ocm_random_forest/) | A random forest on 12,708 catalysis experiments: honest scores, overfitting, what matters, prediction and the next experiment to do |
| [outbreak_and_hospital_beds](outbreak_and_hospital_beds/) | An outbreak played day by day against the number of hospital beds |
| [pendulum](pendulum/) | The small-angle formula against the true period |
| [potential_well](potential_well/) | A quantum particle in a finite well |
| [principal_component_analysis](principal_component_analysis/) | Turn an axis to capture the most variance, then read components, scores and a biplot |
| [q_learning_grid_world](q_learning_grid_world/) | An agent learns its way through a small maze by trial and error (some parts are not right yet) |
| [random_walk](random_walk/) | How a random walk turns into diffusion |
| [reaction_kinetics](reaction_kinetics/) | Zero, first and second order reactions, half-lives and the effect of temperature |
| [sindy](sindy/) | Finds the equation behind noisy time series (Van der Pol, damped spring, Lorenz, or your own CSV) |
| [sindy_against_neural_network](sindy_against_neural_network/) | SINDy beside a small neural network on the same noisy data: which one still holds outside the training range |
| [sorting_algorithms](sorting_algorithms/) | Quicksort against bubble sort, step by step |
| [support_vector_machine](support_vector_machine/) | How a support vector machine separates two classes: margin, support vectors, C, and why a kernel helps |
| [waves](waves/) | Waves for high school students |
