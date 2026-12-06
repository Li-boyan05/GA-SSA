function [best_fit, convergence_curve] = MonteCarlo_Algorithm(init_pop, fobj, lb, ub, dim, n, iter)
%MONTECARLO_ALGORITHM  Monte Carlo (MC) random search baseline.
%   [best_fit, convergence_curve] = MonteCarlo_Algorithm(init_pop, fobj, lb, ub, dim, n, iter)
%
%   Draws n uniform samples in [lb, ub] per iteration and keeps the best.
%   See GA_SSA_Algorithm for the common input/output interface.

    % Expand scalar bounds to vectors
    if isscalar(lb)
        lb = ones(1, dim) * lb;
        ub = ones(1, dim) * ub;
    end

    convergence_curve = zeros(1, iter);

    % Evaluate the initial population
    fitness = zeros(n, 1);
    for i = 1:n
        fitness(i) = fobj(init_pop(i, :));
    end
    [best_fit, ~] = min(fitness);

    convergence_curve(1) = best_fit;

    % Random search loop
    for t = 2:iter
        % Draw n new uniform samples in [lb, ub]
        new_samples = lb + (ub - lb) .* rand(n, dim);

        for i = 1:n
            f_val = fobj(new_samples(i, :));
            if f_val < best_fit
                best_fit = f_val;
            end
        end

        convergence_curve(t) = best_fit;
    end
end
