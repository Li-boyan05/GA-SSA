function summary = run_benchmark(experiment)
%RUN_BENCHMARK  Benchmark GA-SSA and the baseline optimizers.
%   summary = run_benchmark(experiment) runs one experiment preset, prints
%   the summary table and writes all outputs to results/<experiment>/:
%     summary.csv       average rank, CPS, average time, Wilcoxon W/T/L
%     per_function.csv  mean and standard deviation of the final value
%     raw_results.mat   final values, run times and mean convergence curves
%     convergence.pdf   mean convergence curves
%
%   Presets (the first algorithm is the reference of the Wilcoxon test)
%     'primary'        GA, PSO, BA on the classical 23 functions
%     'advanced'       SSA, GWO, GOA on the classical 23 functions
%     'comprehensive'  SSA, GA, MC, SQP, SA on CEC2022
%     'proposed'       GA-SSA, SSA, GA, MC, SQP, SA on CEC2022 (default)
%
%   Requires the Statistics and Machine Learning Toolbox (tiedrank,
%   ranksum) and, for the SQP baseline, the Optimization Toolbox.
%   The CEC2022 functions must be compiled first (see README).

    if nargin < 1, experiment = 'proposed'; end

    % --- Settings ---
    n      = 50;     % population size
    iter   = 500;    % maximum number of iterations
    runs   = 50;     % independent runs per function
    dimCEC = 10;     % CEC2022 dimension (2, 10 or 20)
    alpha  = 0.05;   % significance level of the Wilcoxon rank-sum test

    % --- Paths ---
    root = fileparts(mfilename('fullpath'));
    addpath(fullfile(root, 'algorithms'), ...
            fullfile(root, 'benchmarks', 'classic23'), ...
            fullfile(root, 'benchmarks', 'cec2022'), ...
            fullfile(root, 'utils'));

    % --- Experiment presets ---
    switch experiment
        case 'primary'
            suite = 'classic23';
            algs  = {@GA_Algorithm, @PSO_Algorithm, @BA_Algorithm};
            names = {'GA', 'PSO', 'BA'};
        case 'advanced'
            suite = 'classic23';
            algs  = {@SSA_Algorithm, @GWO_Algorithm, @GOA_Algorithm};
            names = {'SSA', 'GWO', 'GOA'};
        case 'comprehensive'
            suite = 'cec2022';
            algs  = {@SSA_Algorithm, @GA_Algorithm, @MonteCarlo_Algorithm, @SQP_Algorithm, @SA_Algorithm};
            names = {'SSA', 'GA', 'MC', 'SQP', 'SA'};
        case 'proposed'
            suite = 'cec2022';
            algs  = {@GA_SSA_Algorithm, @SSA_Algorithm, @GA_Algorithm, ...
                     @MonteCarlo_Algorithm, @SQP_Algorithm, @SA_Algorithm};
            names = {'GA-SSA', 'SSA', 'GA', 'MC', 'SQP', 'SA'};
        otherwise
            error('run_benchmark:unknownExperiment', ...
                'Unknown experiment "%s". Use primary, advanced, comprehensive or proposed.', experiment);
    end

    % --- Benchmark suite ---
    switch suite
        case 'classic23'
            nFunc = 23;
        case 'cec2022'
            nFunc = 12;
            if exist('cec22_func', 'file') ~= 3
                error('run_benchmark:noMex', ...
                    'cec22_func is not compiled. Run "mex cec22_func.cpp" in benchmarks/cec2022 first.');
            end
            % cec22_func reads its data from ./input_data, so run from that folder
            oldDir = cd(fullfile(root, 'benchmarks', 'cec2022'));
            restoreDir = onCleanup(@() cd(oldDir)); %#ok<NASGU>
            clear mex   % release data cached by a previous run of cec22_func
    end

    % --- Runs ---
    nAlg     = numel(algs);
    finalFit = zeros(nAlg, nFunc, runs);   % best value at the end of each run
    runTime  = zeros(nAlg, nFunc, runs);   % wall-clock time of each run (s)
    curves   = zeros(nAlg, nFunc, iter);   % mean best-so-far curves

    rng('default');
    for f = 1:nFunc
        [lb, ub, dim, fobj] = get_problem(suite, f, dimCEC);
        allCurves = zeros(nAlg, runs, iter);
        for r = 1:runs
            seed = 100 * r;
            rng(seed, 'twister');
            init_pop = lb + (ub - lb) .* rand(n, dim);   % shared initial population
            for a = 1:nAlg
                rng(seed, 'twister');
                tStart = tic;
                [finalFit(a, f, r), curve] = algs{a}(init_pop, fobj, lb, ub, dim, n, iter);
                runTime(a, f, r) = toc(tStart);
                allCurves(a, r, :) = curve;
            end
        end
        curves(:, f, :) = mean(allCurves, 2);
        fprintf('[%s] F%d/%d done\n', experiment, f, nFunc);
    end

    % --- Metrics ---
    % Ranking and CPS use the mean final value per function. Both are
    % unchanged if the known optimum is subtracted, so they equal the
    % error-based definitions.
    meanFit = mean(finalFit, 3);           % nAlg x nFunc
    stdFit  = std(finalFit, 0, 3);

    % Average rank (rank 1 = smallest mean value; ties share the average rank)
    ranks = zeros(nAlg, nFunc);
    for f = 1:nFunc
        ranks(:, f) = tiedrank(meanFit(:, f));
    end
    avgRank = mean(ranks, 2);

    % Comprehensive Performance Score (CPS), 1 = best in the group on every function
    Emax = max(meanFit, [], 1);
    Emin = min(meanFit, [], 1);
    cps  = mean((Emax - meanFit) ./ (Emax - Emin + eps), 2);

    % Average wall-clock time per run
    avgTime = mean(reshape(runTime, nAlg, []), 2);

    % Wilcoxon rank-sum test against the reference (first) algorithm.
    % Win/Tie/Loss are counted from the competitor's point of view.
    W = nan(nAlg, 1); T = nan(nAlg, 1); L = nan(nAlg, 1);
    for a = 2:nAlg
        W(a) = 0; T(a) = 0; L(a) = 0;
        for f = 1:nFunc
            ref = squeeze(finalFit(1, f, :));
            cmp = squeeze(finalFit(a, f, :));
            p = ranksum(cmp, ref);
            if isnan(p) || p >= alpha
                T(a) = T(a) + 1;
            elseif mean(cmp) < mean(ref)
                W(a) = W(a) + 1;
            else
                L(a) = L(a) + 1;
            end
        end
    end

    summary = table(names(:), avgRank, cps, avgTime, W, T, L, ...
        'VariableNames', {'Algorithm', 'AvgRank', 'CPS', 'AvgTime_s', 'Win', 'Tie', 'Loss'});
    summary = sortrows(summary, 'AvgRank');
    fprintf('\n%s: %s suite, %d runs x %d iterations, W/T/L vs %s\n', ...
        experiment, suite, runs, iter, names{1});
    disp(summary);

    perFunc = table(compose('F%d', (1:nFunc)'), 'VariableNames', {'Function'});
    for a = 1:nAlg
        base = matlab.lang.makeValidName(names{a});
        perFunc.([base '_mean']) = meanFit(a, :)';
        perFunc.([base '_std'])  = stdFit(a, :)';
    end

    % --- Outputs ---
    outDir = fullfile(root, 'results', experiment);
    if ~exist(outDir, 'dir'), mkdir(outDir); end
    writetable(summary, fullfile(outDir, 'summary.csv'));
    writetable(perFunc, fullfile(outDir, 'per_function.csv'));
    save(fullfile(outDir, 'raw_results.mat'), 'finalFit', 'runTime', 'curves', 'names', ...
        'suite', 'n', 'iter', 'runs', 'dimCEC');
    fig = plot_convergence(curves, names, runs);
    exportgraphics(fig, fullfile(outDir, 'convergence.pdf'), 'ContentType', 'vector');
    fprintf('Results written to %s\n', outDir);
end

function [lb, ub, dim, fobj] = get_problem(suite, f, dimCEC)
%GET_PROBLEM  Bounds, dimension and objective handle of benchmark function f.
    switch suite
        case 'classic23'
            [lb, ub, dim, fobj] = Classic23_Functions(sprintf('F%d', f));
        case 'cec2022'
            lb = -100; ub = 100; dim = dimCEC;
            fobj = @(x) cec22_func(x(:), f);   % cec22_func expects a column vector
    end
end
