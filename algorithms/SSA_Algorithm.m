function [Global_Best_Score, Convergence_curve] = SSA_Algorithm(init_pop, fobj, lb, ub, dim, n, iter)
%SSA_ALGORITHM  Sparrow Search Algorithm (SSA) baseline.
%   [Global_Best_Score, Convergence_curve] = SSA_Algorithm(init_pop, fobj, lb, ub, dim, n, iter)
%
%   On top of the standard discoverer / follower / scout updates, this
%   variant applies elite opposition-based learning (EOBL) and a
%   Cauchy-Gaussian mixed mutation to the best solution.
%   See GA_SSA_Algorithm for the common input/output interface.

    % --- Parameters ---
    ST = 0.8;            % safety threshold
    PD = 0.2;            % proportion of discoverers
    SD = 0.2;            % proportion of scouts (sparrows aware of danger)
    pNum = round(n * PD);

    if isscalar(lb), lb = ones(1, dim) * lb; ub = ones(1, dim) * ub; end

    X = init_pop;
    Fitness = zeros(1, n);
    for i = 1:n
        Fitness(i) = fobj(X(i,:));
    end

    [Global_Best_Score, best_idx] = min(Fitness);
    Global_Best_Pos = X(best_idx, :);

    Convergence_curve = zeros(1, iter);
    Convergence_curve(1) = Global_Best_Score;

    % --- Main loop ---
    for t = 2:iter
        [~, sortIndex] = sort(Fitness);
        [fmax, worst_idx] = max(Fitness);
        Worse_pos = X(worst_idx, :);

        % Linearly decreasing factor (exploration -> exploitation)
        a = 2 - t * (2 / iter);

        % --- 1. Discoverer update ---
        r2 = rand;
        for i = 1 : pNum
            idx = sortIndex(i);
            if r2 < ST
                % Exponential contraction plus a perturbation scaled by the distance to the best
                X(idx, :) = X(idx, :) * exp(-i / (rand * iter)) + ...
                            0.1 * randn(1, dim) .* (abs(X(idx, :) - Global_Best_Pos));
            else
                X(idx, :) = X(idx, :) + randn(1, dim);
            end
            X(idx, :) = Bounds_Check(X(idx, :), lb, ub);
            Fitness(idx) = fobj(X(idx, :));
        end

        % --- 2. Follower update ---
        for i = (pNum + 1) : n
            idx = sortIndex(i);
            if i > n/2
                X(idx, :) = randn(1, dim) .* exp((Worse_pos - X(idx, :)) / i^2);
            else
                A = floor(rand(1, dim) * 2) * 2 - 1;
                L_prime = A' * (A * A' + eps)^-1;
                % Move toward the best, scaled by the distance feedback and factor a
                X(idx, :) = Global_Best_Pos + abs(X(idx, :) - Global_Best_Pos) .* L_prime' .* a;
            end
            X(idx, :) = Bounds_Check(X(idx, :), lb, ub);
            Fitness(idx) = fobj(X(idx, :));
        end

        % --- 3. Scout (danger-aware) update ---
        rand_idx = randperm(n);
        b = rand_idx(1:round(n*SD));
        for j = 1 : length(b)
            idx = b(j);
            if Fitness(idx) > Global_Best_Score
                X(idx, :) = Global_Best_Pos + randn(1, dim) .* abs(X(idx, :) - Global_Best_Pos);
            else
                X(idx, :) = X(idx, :) + (2*rand-1) * abs(X(idx, :) - Worse_pos) / (Fitness(idx) - fmax + eps);
            end
            X(idx, :) = Bounds_Check(X(idx, :), lb, ub);
            Fitness(idx) = fobj(X(idx, :));
        end

        % --- 4. Elite opposition-based learning (EOBL) ---
        k = rand;
        E_Opposite = (lb + ub) * k - Global_Best_Pos;
        E_Opposite = Bounds_Check(E_Opposite, lb, ub);
        fit_O = fobj(E_Opposite);
        if fit_O < Global_Best_Score
            Global_Best_Score = fit_O;
            Global_Best_Pos = E_Opposite;
        end

        % --- 5. Cauchy-Gaussian mixed mutation of the best solution (probability 0.2) ---
        if rand < 0.2
            r1 = rand;   % weight between the Cauchy and Gaussian components
            mutation_pos = Global_Best_Pos + (r1 * tan(pi*(rand(1,dim)-0.5)) + (1-r1) * randn(1,dim)) .* Global_Best_Pos;
            mutation_pos = Bounds_Check(mutation_pos, lb, ub);
            fit_M = fobj(mutation_pos);
            if fit_M < Global_Best_Score
                Global_Best_Score = fit_M;
                Global_Best_Pos = mutation_pos;
            end
        end

        % Update the best solution
        [current_min, current_idx] = min(Fitness);
        if current_min < Global_Best_Score
            Global_Best_Score = current_min;
            Global_Best_Pos = X(current_idx, :);
        end
        Convergence_curve(t) = Global_Best_Score;
    end
end

function pos = Bounds_Check(pos, lb, ub)
%BOUNDS_CHECK  Clip a position to [lb, ub].
    pos = max(pos, lb);
    pos = min(pos, ub);
end
