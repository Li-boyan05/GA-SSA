function [best_fit, convergence_curve] = SQP_Algorithm(init_pop, fobj, lb, ub, dim, n, iter)
%SQP_ALGORITHM  Sequential Quadratic Programming (SQP) local-search baseline.
%   [best_fit, convergence_curve] = SQP_Algorithm(init_pop, fobj, lb, ub, dim, n, iter)
%
%   Runs fmincon with the 'sqp' algorithm from the best member of init_pop.
%   Iteration limits and tolerances use the MATLAB defaults. The objective
%   value of every SQP iteration is recorded; after SQP stops, the curve is
%   padded with the final value up to length iter.
%   Requires the Optimization Toolbox.
%   See GA_SSA_Algorithm for the common input/output interface.

    % 1. Expand scalar bounds to vectors
    if isscalar(lb)
        lb = ones(1, dim) * lb;
        ub = ones(1, dim) * ub;
    end
    % 2. Start from the best individual of the shared initial population,
    %    so that all algorithms share the same value at iteration 1
    initial_fitness = zeros(n, 1);
    for i = 1:n
        initial_fitness(i) = fobj(init_pop(i, :));
    end
    [f_min_init, best_idx] = min(initial_fitness);
    x0 = init_pop(best_idx, :);

    % 3. Solver settings: fmincon SQP with MATLAB default limits and tolerances
    options = optimoptions('fmincon', ...
        'Algorithm', 'sqp', ...          % sequential quadratic programming
        'Display', 'off', ...
        'OutputFcn', @save_history);

    global history_fitness
    history_fitness = [f_min_init]; % first point: best value of the initial population

    % 4. Optimization
    try
        [~, best_fit] = fmincon(fobj, x0, [], [], [], [], lb, ub, [], options);
    catch
        best_fit = f_min_init;
    end

    % 5. Convergence curve of length iter
    actual_len = length(history_fitness);
    convergence_curve = zeros(1, iter);

    if actual_len >= iter
        convergence_curve = history_fitness(1:iter);
    else
        % Pad the remaining iterations with the final value
        convergence_curve(1:actual_len) = history_fitness;
        convergence_curve(actual_len+1:end) = best_fit;
    end

    % Make sure the first point equals the initial best value
    convergence_curve(1) = f_min_init;

    clear global history_fitness
end

function stop = save_history(~, optimValues, state)
%SAVE_HISTORY  fmincon output function that records the objective value per iteration.
    global history_fitness
    stop = false;
    if strcmp(state, 'iter')
        history_fitness = [history_fitness, optimValues.fval];
    end
end
