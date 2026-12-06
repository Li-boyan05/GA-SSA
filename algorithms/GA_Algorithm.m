function [gBestScore, Convergence_curve] = GA_Algorithm(init_pop, fobj, lb, ub, dim, n, iter)
%GA_ALGORITHM  Real-coded Genetic Algorithm (GA) baseline.
%   [gBestScore, Convergence_curve] = GA_Algorithm(init_pop, fobj, lb, ub, dim, n, iter)
%
%   Roulette-wheel selection on shifted fitness, arithmetic crossover,
%   Gaussian mutation with a step size that shrinks over the iterations,
%   and elitism (the best individual replaces the worst offspring).
%   See GA_SSA_Algorithm for the common input/output interface.

    % --- Parameters ---
    Pc = 0.8;                   % crossover probability
    Pm = 0.1;                   % mutation probability

    % Expand scalar bounds to vectors
    if isscalar(lb)
        lb_vec = ones(1, dim) * lb;
        ub_vec = ones(1, dim) * ub;
    else
        lb_vec = lb;
        ub_vec = ub;
    end

    % Initial mutation step (shrinks over the iterations for finer local search)
    initial_mutation_range = 0.1 * (ub_vec - lb_vec);

    % --- Initialization ---
    X = init_pop;
    fitness = zeros(1, n);
    Convergence_curve = zeros(1, iter);

    for i = 1:n
        fitness(i) = fobj(X(i, :));
    end

    [gBestScore, bestIdx] = min(fitness);
    gBestIndividual = X(bestIdx, :);
    Convergence_curve(1) = gBestScore;

    % --- Evolution loop ---
    for t = 2:iter
        % 1. Roulette-wheel selection
        % Shift fitness so that all weights are positive and smaller values
        % (minimization) receive larger selection probabilities.
        f_min = min(fitness);
        f_max = max(fitness);
        f_transformed = (f_max - fitness) + (f_max - f_min) * 0.1 + eps;

        prob = f_transformed / sum(f_transformed);
        cum_prob = cumsum(prob);

        new_pop = zeros(n, dim);
        for i = 1:n
            r = rand();
            idx = find(cum_prob >= r, 1, 'first');
            if isempty(idx), idx = 1; end
            new_pop(i, :) = X(idx, :);
        end

        % 2. Arithmetic crossover
        for i = 1:2:n-1
            if rand() < Pc
                alpha = rand();
                parent1 = new_pop(i, :);
                parent2 = new_pop(i+1, :);
                new_pop(i, :) = alpha * parent1 + (1 - alpha) * parent2;
                new_pop(i+1, :) = alpha * parent2 + (1 - alpha) * parent1;
            end
        end

        % 3. Gaussian mutation on one random dimension
        % The step shrinks linearly with the iteration count.
        current_mutation_range = initial_mutation_range * (1 - t/iter);
        for i = 1:n
            if rand() < Pm
                m_dim = randi(dim);
                new_pop(i, m_dim) = new_pop(i, m_dim) + current_mutation_range(m_dim) * randn();
            end
        end

        % 4. Bound handling
        for i = 1:n
            new_pop(i, :) = max(min(new_pop(i, :), ub_vec), lb_vec);
        end

        % 5. Evaluation
        for i = 1:n
            fitness(i) = fobj(new_pop(i, :));
        end

        % 6. Elitism: replace the worst offspring with the best individual so far
        [currentWorstScore, worstIdx] = max(fitness);
        if gBestScore < currentWorstScore
            new_pop(worstIdx, :) = gBestIndividual;
            fitness(worstIdx) = gBestScore;
        end

        % Update the population and the best solution
        X = new_pop;
        [currentBestScore, bestIdx] = min(fitness);
        if currentBestScore < gBestScore
            gBestScore = currentBestScore;
            gBestIndividual = X(bestIdx, :);
        end

        Convergence_curve(t) = gBestScore;
    end
end
