function [best_cost, convergence_curve] = SA_Algorithm(init_pop, fobj, lb, ub, dim, n, iter)
%SA_ALGORITHM  Simulated Annealing (SA) baseline.
%   [best_cost, convergence_curve] = SA_Algorithm(init_pop, fobj, lb, ub, dim, n, iter)
%
%   Single-solution search that starts from the best member of init_pop,
%   uses a uniform perturbation whose size shrinks with the temperature,
%   and the Metropolis acceptance rule. One new solution is evaluated per
%   iteration. See GA_SSA_Algorithm for the common input/output interface.

    % 1. Parameters (cooling rate adapted to the iteration budget)
    initial_temperature = 100;    % initial temperature
    min_temperature = 1e-10;      % final temperature
    % Geometric cooling that reaches min_temperature after iter iterations
    cooling_rate = (min_temperature / initial_temperature)^(1 / iter);

    % 2. Start from the best individual of the initial population
    fitness = zeros(1, n);
    for i = 1:n
        fitness(i) = fobj(init_pop(i,:));
    end
    [best_cost, best_idx] = min(fitness);
    current_solution = init_pop(best_idx, :);
    best_solution = current_solution;
    current_cost = best_cost;

    current_temperature = initial_temperature;
    convergence_curve = zeros(1, iter);

    % 3. Annealing loop
    for t = 1:iter
        % Perturbation whose step size shrinks with the temperature
        step_size = (ub - lb) * 0.1 * (current_temperature / initial_temperature);
        new_solution = current_solution + (rand(1, dim) - 0.5) .* step_size;

        % Bound handling
        new_solution = max(min(new_solution, ub), lb);

        new_cost = fobj(new_solution);

        % Metropolis criterion
        delta_e = new_cost - current_cost;

        if delta_e < 0 % accept a better solution
            current_solution = new_solution;
            current_cost = new_cost;
        else % accept a worse solution with probability exp(-delta_e / T)
            if rand < exp(-delta_e / current_temperature)
                current_solution = new_solution;
                current_cost = new_cost;
            end
        end

        % Update the best solution
        if current_cost < best_cost
            best_cost = current_cost;
            best_solution = current_solution;
        end

        convergence_curve(t) = best_cost;

        % Cooling
        current_temperature = current_temperature * cooling_rate;
    end
end
