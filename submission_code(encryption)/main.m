% Set hyperparameters
admm_max_iter = 50;
admm_tol = 1e-5;
admm_rho = 100;

fw_max_iter = 20;
fw_tol = 1e-10;
fw_tol_curv = 1e-10;

% Dataset root path
dataRoot = './dataset';
datasetName = 'lawschool';

tpath = fullfile(dataRoot, [datasetName '.mat']);


% Load data
mat = load(tpath);
X = mat.X;
g = double(mat.g); % Sensitive attribute
y = double(mat.y); % True labels
r = length(unique(g));

alpha_candidates = [1];  % Alpha value array
m_candidates = [6*r];

k = length(unique(y));

% Iterate through alpha and m values
idx = 1;
for alpha_idx = 1:length(alpha_candidates)
    alpha = alpha_candidates(alpha_idx);
    for m_idx = 1:length(m_candidates)
        m = m_candidates(m_idx);
        fprintf('\n===== Running dataset: %s, α=%.2f, m=%d =====\n', datasetName, alpha, m);

        % Run algorithm and time it
        start_time = tic;

        % Get anchor points
        anchor_idx = graphgen_anchor(X, m, g);

        % Cluster anchors
        [anchor_labels,~] = SpFC_unnormalized(datasetName, anchor_idx);

        % Solve anchor graph

        admm_options.rho = admm_rho;
        admm_options.max_iter = admm_max_iter;
        admm_options.tol = admm_tol;
        admm_options.verbose = false; % Suppress ADMM output

        fw_options.tol = fw_tol;
        fw_options.fw_tol_curv = fw_tol_curv;
        fw_options.max_iter = fw_max_iter;

        Z = solve_dual_group_admm(X,g, anchor_labels,anchor_idx, alpha, admm_options, fw_options);

        % Label propagation
        pred_labels = label_Propagation(Z, anchor_labels , k,anchor_idx);

        elapsed_time = toc(start_time);

        % Compute metrics
        fair_metrics = eval_metrics(pred_labels, y, g);
        result = [fair_metrics, elapsed_time];

        % Display result with dataset info
        fprintf('Dataset: %s, m=%d, α=%.2f\n', datasetName, m, alpha);
        disp('Result:');
        disp(result);

        idx = idx + 1;
        fprintf('\n'); % Add blank line for readability
    end
end
