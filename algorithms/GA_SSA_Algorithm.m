function [Global_Best_Score, Convergence_curve, Global_Best_Pos] = GA_SSA_Algorithm(init_pop, fobj, lb, ub, dim, n, iter)
%GA_SSA_ALGORITHM  Hybrid Genetic Algorithm - Sparrow Search Algorithm (GA-SSA).
%   [Global_Best_Score, Convergence_curve, Global_Best_Pos] = GA_SSA_Algorithm(init_pop, fobj, lb, ub, dim, n, iter)
%
%   Each iteration runs three stages:
%     Stage 1  Sparrow search: sine-based discoverers, DE / Levy-flight
%              followers, and random immigration of the worst 10%.
%     Stage 2  Genetic layer: tournament selection, uniform crossover and
%              greedy retention.
%     Stage 3  Stagnation control: precision micro-mining around the best
%              solution, or a breakout that re-initializes 20% of the
%              population after prolonged stagnation.
%
%   Inputs (common to every algorithm in this folder)
%     init_pop  n-by-dim initial population, shared by all algorithms
%     fobj      objective function handle, f = fobj(x) for a 1-by-dim row x
%     lb, ub    lower / upper bounds (scalars or 1-by-dim vectors)
%     dim       problem dimension
%     n         population size
%     iter      maximum number of iterations
%
%   Outputs
%     Global_Best_Score  best objective value found
%     Convergence_curve  1-by-iter best-so-far value at each iteration
%     Global_Best_Pos    1-by-dim best solution found

    % --- Parameters ---
    ST = 0.8; PD = 0.2; SD = 0.2;   % safety threshold, discoverer ratio, scout ratio
    pNum = round(n * PD);           % number of discoverers
    Pc = 0.85;                      % crossover probability
    F_base = 0.5;                   % differential scaling factor

    % Expand scalar bounds to vectors
    if isscalar(lb), lb = ones(1, dim) .* lb; end
    if isscalar(ub), ub = ones(1, dim) .* ub; end

    X = init_pop;
    Fitness = zeros(1, n);
    for i = 1:n, Fitness(i) = fobj(X(i,:)); end

    [Global_Best_Score, best_idx] = min(Fitness);
    Global_Best_Pos = X(best_idx, :);
    Convergence_curve = zeros(1, iter);

    stagnation_count = 0;

    for t = 1:iter
        % Dynamic diversity weight: the pull toward the best decreases over time
        w = 0.9 * (1 - t/iter);

        [~, sortIndex] = sort(Fitness);

        % ===== Stage 1, Step 1: discoverer update =====
        r2 = rand;
        for i = 1 : pNum
            idx = sortIndex(i);
            if r2 < ST
                r1_sine = 2 * pi * rand;
                X(idx, :) = X(idx, :) .* abs(sin(r1_sine)) + ...
                            rand * sin(r1_sine) .* (0.618 * Global_Best_Pos - 0.382 * X(idx, :));
            else
                X(idx, :) = X(idx, :) + randn(1, dim) .* exp(-t/(0.1*iter));
            end
            X(idx, :) = Bounds_Check(X(idx, :), lb, ub);
            Fitness(idx) = fobj(X(idx, :));
        end

        % ===== Stage 1, Step 2: follower update =====
        for i = (pNum + 1) : n
            idx = sortIndex(i);
            if i > n/2
                % Levy flight around the global best
                X(idx, :) = Global_Best_Pos + Levy(dim) .* (X(idx, :) - Global_Best_Pos);
            else
                % DE/current-to-best/1 operator
                r_idx = randperm(n, 2);
                X(idx, :) = X(idx, :) + w * rand * (Global_Best_Pos - X(idx, :)) + ...
                            F_base * (X(r_idx(1), :) - X(r_idx(2), :));
            end
            X(idx, :) = Bounds_Check(X(idx, :), lb, ub);
            Fitness(idx) = fobj(X(idx, :));
        end

        % ===== Stage 1, Step 3: random immigration =====
        % Re-initialize the worst 10% uniformly over the search space
        RI_num = max(1, round(n * 0.1));
        for i = 1 : RI_num
            idx = sortIndex(n - i + 1);
            X(idx, :) = lb + rand(1, dim) .* (ub - lb);
            Fitness(idx) = fobj(X(idx, :));
        end

        % ===== Stage 2, Step 4: genetic layer =====
        new_pop = X;
        % Binary tournament selection
        for i = 1:n
            idx1 = randi(n); idx2 = randi(n);
            if Fitness(idx1) < Fitness(idx2), new_pop(i,:) = X(idx1,:); else, new_pop(i,:) = X(idx2,:); end
        end
        % Uniform crossover
        for i = 1:2:n-1
            if rand < Pc
                mask = rand(1,dim) > 0.5;
                p1 = new_pop(i,:); p2 = new_pop(i+1,:);
                new_pop(i,mask) = p2(mask); new_pop(i+1,mask) = p1(mask);
            end
        end

        % Greedy retention: keep an offspring only if it improves on the current individual
        for i = 1:n
            new_pop(i,:) = Bounds_Check(new_pop(i,:), lb, ub);
            f_new = fobj(new_pop(i,:));
            if f_new < Fitness(i)
                X(i,:) = new_pop(i,:);
                Fitness(i) = f_new;
            end
        end

        % ===== Stage 3, Step 5: best-solution update and stagnation control =====
        [tmp_best_score, tmp_best_idx] = min(Fitness);
        if tmp_best_score < Global_Best_Score
            Global_Best_Score = tmp_best_score;
            Global_Best_Pos = X(tmp_best_idx, :);
            stagnation_count = 0;
        else
            stagnation_count = stagnation_count + 1;
        end

        % Precision micro-mining around the best solution
        if stagnation_count < 5
            Local_X = Global_Best_Pos + (randn(1,dim) .* (ub-lb) * 1e-6) * exp(-t/(0.05*iter));
            Local_X = Bounds_Check(Local_X, lb, ub);
            f_l = fobj(Local_X);
            if f_l < Global_Best_Score
                Global_Best_Score = f_l; Global_Best_Pos = Local_X;
            end
        end

        % Stagnation breakout: re-initialize 20% of the population
        if stagnation_count > 12
            for i = 1:round(n*0.2)
                idx = randi(n);
                X(idx, :) = lb + rand(1, dim) .* (ub - lb);
                Fitness(idx) = fobj(X(idx, :));
            end
            stagnation_count = 0;
        end

        Convergence_curve(t) = Global_Best_Score;
    end
end

function L = Levy(dim)
%LEVY  Levy-flight step (Mantegna's algorithm, beta = 1.5).
    beta = 1.5;
    sigma = (gamma(1+beta) * sin(pi*beta/2) / (gamma((1+beta)/2) * beta * 2^((beta-1)/2)))^(1/beta);
    u = randn(1, dim) * sigma;
    v = randn(1, dim);
    L = u ./ (abs(v).^(1/beta));
end

function pos = Bounds_Check(pos, lb, ub)
%BOUNDS_CHECK  Clip a position to [lb, ub].
    pos = max(pos, lb);
    pos = min(pos, ub);
end
