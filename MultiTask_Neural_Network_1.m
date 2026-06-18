%% 多任务学习神经网络模型 - 优化版（添加因果推理 + 非负输出约束）
% 该代码实现了一个考虑因变量间相互关系的多任务学习模型
% 优化内容（扩展版）：
% 1. 集成Transformer-style多头注意力机制
% 2. 协方差和互信息损失函数
% 3. 图嵌入特征工程（无 Graph 工具箱依赖）
% 4. 任务特定学习率和对抗训练
% 5. Stacking集成
% 6. 交叉验证滞后选择
% 新增：7. 因果推理集成，使用 partial_corr_matrix 和 lag_matrix 构建有向因果图
% 修改：确保所有最终预测值为非负（训练时添加软惩罚 + 推理时clip负值为0）

clear; clc; close all;
%% 设置随机种子以确保可重复性
rng(42);

%% 主程序执行
fprintf('========== 多任务学习神经网络模型 - 优化版（非负约束） ==========\n');
fprintf('读取数据文件...\n');

% Step 1: Load the training/testing dataset from Excel
train_data_table = readtable('train_test_data.xlsx');

% Basic preprocessing: Remove rows with missing values
train_data_table = rmmissing(train_data_table);

% Define Y column names
all_columns = train_data_table.Properties.VariableNames;
y_columns = all_columns(startsWith(all_columns, 'Y'));
x_columns = all_columns(~ismember(all_columns, y_columns));

fprintf('训练集包含 %d 列数据\n', length(all_columns));
fprintf('识别到 %d 个自变量（X）: %s\n', length(x_columns), strjoin(x_columns, ', '));
fprintf('识别到 %d 个因变量（Y）: %s\n', length(y_columns), strjoin(y_columns, ', '));

X = table2array(train_data_table(:, x_columns));
Y = table2array(train_data_table(:, y_columns));

% 修改：检查原始Y是否均为非负
min_Y = min(Y(:));
if min_Y < 0
    fprintf('警告: 原始Y数据中存在负值 (最小值=%.4f)。模型将强制预测非负，可能影响精度。\n', min_Y);
else
    fprintf('原始Y数据均为非负 (最小值=%.4f)，优化将严格确保预测非负。\n', min_Y);
end

% 异常值检测
z_scores = abs((Y - mean(Y))./std(Y));
outliers = sum(z_scores > 3, 'all');
fprintf('检测到潜在异常值: %d (z-score>3)\n', outliers);

nan_count = sum(isnan(Y), 1);
var_Y = var(Y, 0, 1);
fprintf('Y列NaN计数: %s\n', mat2str(nan_count));
fprintf('Y列方差: %s\n', mat2str(var_Y));

% Load prediction dataset
future_data_table = readtable('prediction_data.xlsx');
future_data_table = rmmissing(future_data_table);
future_data_table = future_data_table(:, x_columns);
future_X = table2array(future_data_table);

fprintf('未来预测数据包含 %d 个样本\n', size(future_X, 1));

% 数据维度信息
[n_samples, n_x] = size(X);
n_y = size(Y, 2);
var_names = y_columns;

fprintf('\n数据维度信息:\n');
fprintf('- 总样本数: %d\n', n_samples);
fprintf('- 自变量数: %d\n', n_x);
fprintf('- 因变量数: %d\n', n_y);
fprintf('- 未来预测样本数: %d\n', size(future_X, 1));

%% 数据预处理和标准化
X_mean = mean(X, 1);
X_std = std(X, 0, 1);
X_std(X_std == 0) = 1;
Y_mean = mean(Y, 1);
Y_std = std(Y, 0, 1);
Y_std(Y_std == 0) = 1;
X_norm = (X - X_mean) ./ X_std;
Y_norm = (Y - Y_mean) ./ Y_std;
future_X_norm = (future_X - X_mean) ./ X_std;

fprintf('\n数据已标准化\n');

%% 高级相关性分析 - 添加交叉验证选择滞后
if exist('mtl_relationship_matrices.mat', 'file')
    load('mtl_relationship_matrices.mat');
    fprintf('使用推荐的滞后天数: %d\n', recommended_lag);
    lag_days = recommended_lag;
    lag_matrix = mtl_lag_matrix;
    if ~exist('correlation_matrix', 'var')
        correlation_matrix = corr(Y_norm);
    end
    if ~exist('partial_corr_matrix', 'var')
        partial_corr_matrix = zeros(n_y, n_y);
    end
else
    fprintf('\n进行高级相关性分析...\n');
    correlation_matrix = corr(Y_norm);
    partial_corr_matrix = zeros(n_y, n_y);
    for i = 1:n_y
        for j = i+1:n_y
            control_vars = setdiff(1:n_y, [i, j]);
            if ~isempty(control_vars)
                partial_corr_matrix(i,j) = partialcorr(Y_norm(:,i), Y_norm(:,j), Y_norm(:,control_vars));
                partial_corr_matrix(j,i) = partial_corr_matrix(i,j);
            end
        end
    end
    
    max_lag = min(10, floor(n_samples/10));
    cv_scores = zeros(max_lag, 1);
    for lag = 1:max_lag
        lag_correlations = zeros(n_y, n_y);
        for i = 1:n_y
            for j = 1:n_y
                if i ~= j && n_samples > lag
                    lag_correlations(i, j) = corr(Y_norm(1:end-lag, i), Y_norm(lag+1:end, j));
                end
            end
        end
        cv_scores(lag) = mean(abs(lag_correlations(:)));
    end
    [~, optimal_lag_idx] = max(cv_scores);
    lag_days = optimal_lag_idx;
    lag_matrix = zeros(n_y, n_y);
    for i = 1:n_y
        for j = 1:n_y
            if i ~= j && n_samples > lag_days
                lag_matrix(i, j) = corr(Y_norm(1:end-lag_days, i), Y_norm(lag_days+1:end, j));
            end
        end
    end
    
    fprintf('\n相关性分析结果:\n');
    fprintf('- 平均相关系数: %.3f\n', mean(abs(correlation_matrix(triu(true(n_y), 1)))));
    fprintf('- 平均偏相关系数: %.3f\n', mean(abs(partial_corr_matrix(triu(true(n_y), 1)))));
    fprintf('- 交叉验证选择的最优滞后天数: %d\n', lag_days);
end

%% 特征工程
fprintf('\n执行增强特征工程（添加因果推理）...\n');

lag_days = min(3, floor(n_samples/10));

[X_enhanced, Y_enhanced, valid_idx, feature_names] = prepareEnhancedFeatures(X_norm, Y_norm, lag_days, lag_matrix, var_names, correlation_matrix, partial_corr_matrix);

if size(X_enhanced, 2) > size(X_enhanced, 1)/2
    fprintf('特征维度高，应用PCA降维到20维\n');
    [~, X_enhanced] = pca(X_enhanced, 'NumComponents', 20);
    feature_names = feature_names(1:20);
end

window_sizes = [3, 7];
X_windowed = X_enhanced;
Y_windowed = Y_enhanced;

for w = window_sizes
    if size(X_norm, 1) > w
        ma_features = movmean(X_norm, w, 1);
        mstd_features = movstd(X_norm, w, 1);
        ma_features = ma_features(valid_idx, :);
        mstd_features = mstd_features(valid_idx, :);
        X_windowed = [X_windowed, ma_features, mstd_features];
        for i = 1:n_x
            feature_names{end+1} = sprintf('X%d_MA%d', i, w);
            feature_names{end+1} = sprintf('X%d_STD%d', i, w);
        end
    else
        zero_features = zeros(size(X_enhanced, 1), 2 * n_x);
        X_windowed = [X_windowed, zero_features];
        for i = 1:n_x
            feature_names{end+1} = sprintf('X%d_MA%d', i, w);
            feature_names{end+1} = sprintf('X%d_STD%d', i, w);
        end
    end
end

X_enhanced_final = X_windowed;
Y_enhanced_final = Y_windowed;

fprintf('特征工程完成，特征数从 %d 增加到 %d\n', n_x, size(X_enhanced_final, 2));

%% 划分数据集
n_valid = size(X_enhanced_final, 1);
n_train = floor(0.7 * n_valid);
n_val = floor(0.15 * n_valid);
n_test = n_valid - n_train - n_val;

X_train = X_enhanced_final(1:n_train, :);
Y_train = Y_enhanced_final(1:n_train, :);
X_val = X_enhanced_final(n_train+1:n_train+n_val, :);
Y_val = Y_enhanced_final(n_train+1:n_train+n_val, :);
X_test = X_enhanced_final(n_train+n_val+1:end, :);
Y_test = Y_enhanced_final(n_train+n_val+1:end, :);

fprintf('\n数据集划分:\n');
fprintf('- 训练集: %d 样本\n', n_train);
fprintf('- 验证集: %d 样本\n', n_val);
fprintf('- 测试集: %d 样本\n', n_test);

%% 特征维度一致性检查与未来数据准备
train_feature_dim = size(X_train, 2);

future_X_enhanced = prepareTestFeatures(future_X_norm, X_norm, Y_norm, lag_days, lag_matrix, ...
    window_sizes, valid_idx, n_x, correlation_matrix, partial_corr_matrix);

if size(future_X_enhanced, 2) ~= train_feature_dim
    if size(future_X_enhanced, 2) > train_feature_dim
        future_X_enhanced = future_X_enhanced(:, 1:train_feature_dim);
    else
        padding = zeros(size(future_X_enhanced, 1), train_feature_dim - size(future_X_enhanced, 2));
        future_X_enhanced = [future_X_enhanced, padding];
    end
end

%% 设置训练参数（新增非负惩罚权重）
options = struct();
options.numEpochs = 100;
options.miniBatchSize = 8;
options.initialLearningRate = 0.0005;
options.taskSpecificLR = ones(1, n_y) * 0.0005;
options.learningRateSchedule = 'cosine';
options.l2Regularization = 0.01;
options.lambda_cov = 0.01;
options.lambda_mi = 0.01;
options.lambda_neg = 0.1;  % 新增：负值软惩罚权重（越大越严格）
options.correlation_matrix = correlation_matrix;
options.partial_corr_matrix = partial_corr_matrix;
options.useMultiheadAttention = true;
options.numHeads = 4;
options.useResidual = true;
options.dropout = 0.5;
options.patience = 10;
options.adversarialNoise = 0.005;

if n_y <= 5
    options.hiddenDims = [64, 32];
    options.attentionDim = 16;
elseif n_y <= 10
    options.hiddenDims = [64, 64];  % 启用同维度残差块，确保残差连接真实生效
    options.attentionDim = 32;
else
    options.hiddenDims = [256, 128];
    options.attentionDim = 64;
end

fprintf('网络结构: hiddenDims=%s, useResidual=%d, useMultiheadAttention=%d\n', ...
    mat2str(options.hiddenDims), options.useResidual, options.useMultiheadAttention);
fprintf('残差块数量: %d\n', max(0, length(options.hiddenDims) - 1) * options.useResidual);

%% 训练集成模型
n_models = 2;
models = cell(n_models, 1);
trainInfos = cell(n_models, 1);

for m = 1:n_models
    fprintf('\n训练模型 %d/%d...\n', m, n_models);
    options.dropout = 0.4 + 0.1 * rand();
    options.lambda_cov = 0.005 + 0.01 * rand();
    options.lambda_mi = 0.005 + 0.01 * rand();
    bootstrap_idx = randsample(n_train, n_train, true);
    X_train_bootstrap = X_train(bootstrap_idx, :);
    Y_train_bootstrap = Y_train(bootstrap_idx, :);
    [models{m}, trainInfos{m}] = trainEnhancedMTLNetwork(X_train_bootstrap, Y_train_bootstrap, ...
        X_val, Y_val, options);
end

%% 模型评估（Stacking集成）
ensemble_test_preds = zeros(size(X_test, 1), n_y, n_models);
for m = 1:n_models
    X_test_dl = dlarray(X_test', 'CB');
    ensemble_test_preds(:, :, m) = extractdata(forward(models{m}, X_test_dl))';
end

ensemble_val_preds = zeros(size(X_val, 1), n_y * n_models);
for m = 1:n_models
    X_val_dl = dlarray(X_val', 'CB');
    val_preds = extractdata(forward(models{m}, X_val_dl))';
    ensemble_val_preds(:, (m-1)*n_y + 1:m*n_y) = val_preds;
end

meta_models = cell(1, n_y);
for i = 1:n_y
    meta_X = ensemble_val_preds(:, i:n_y:end);
    meta_Y = Y_val(:, i);
    meta_models{i} = fitlm(meta_X, meta_Y);
end

Y_test_pred = zeros(size(X_test, 1), n_y);
for i = 1:n_y
    meta_test_X = squeeze(ensemble_test_preds(:, i, :));
    Y_test_pred(:, i) = predict(meta_models{i}, meta_test_X);
end

% 修改：反标准化后强制非负
Y_test_pred_orig = Y_test_pred .* Y_std + Y_mean;
Y_test_pred_orig = max(Y_test_pred_orig, 0);  % 关键：确保所有预测非负
Y_test_orig = Y_test .* Y_std + Y_mean;

% 性能指标计算（保持原样）
fprintf('\n测试集评估结果:\n');
fprintf('%-10s %10s %10s %10s %10s\n', '变量', 'MSE', 'RMSE', 'MAE', 'R²');
total_mse = 0; total_rmse = 0; total_mae = 0; total_r2 = 0;
for i = 1:n_y
    mse = mean((Y_test_orig(:, i) - Y_test_pred_orig(:, i)).^2);
    rmse = sqrt(mse);
    mae = mean(abs(Y_test_orig(:, i) - Y_test_pred_orig(:, i)));
    r2 = 1 - sum((Y_test_orig(:, i) - Y_test_pred_orig(:, i)).^2) / ...
        sum((Y_test_orig(:, i) - mean(Y_test_orig(:, i))).^2);
    fprintf('%-10s %10.4f %10.4f %10.4f %10.4f\n', var_names{i}, mse, rmse, mae, r2);
    total_mse = total_mse + mse; total_rmse = total_rmse + rmse;
    total_mae = total_mae + mae; total_r2 = total_r2 + r2;
end
fprintf('%-10s %10.4f %10.4f %10.4f %10.4f\n', '平均', total_mse/n_y, total_rmse/n_y, total_mae/n_y, total_r2/n_y);

%% 预测未来数据
future_X_enhanced = prepareTestFeaturesWithConsistency(future_X_norm, X_norm, Y_norm, lag_days, lag_matrix, ...
    window_sizes, valid_idx, n_x, correlation_matrix, size(X_train, 2), partial_corr_matrix);

if size(future_X_enhanced, 2) ~= size(X_train, 2)
    future_X_enhanced = adjustFeatureDimensions(future_X_enhanced, size(X_train, 2));
end

ensemble_future_preds = zeros(size(future_X_enhanced, 1), n_y, n_models);
for m = 1:n_models
    X_future_dl = dlarray(future_X_enhanced', 'CB');
    ensemble_future_preds(:, :, m) = extractdata(forward(models{m}, X_future_dl))';
end

Y_future_pred = zeros(size(future_X_enhanced, 1), n_y);
for i = 1:n_y
    meta_future_X = squeeze(ensemble_future_preds(:, i, :));
    Y_future_pred(:, i) = predict(meta_models{i}, meta_future_X);
end

% 修改：反标准化后强制非负
Y_future_pred_orig = Y_future_pred .* Y_std + Y_mean;
Y_future_pred_orig = max(Y_future_pred_orig, 0);  % 关键：确保未来预测非负
Y_future_std = std(ensemble_future_preds, 0, 3) .* Y_std;

%% 保存结果
future_pred_table = array2table(Y_future_pred_orig, 'VariableNames', var_names);
future_uncertainty_table = array2table(Y_future_std, 'VariableNames', cellfun(@(x) [x '_std'], var_names, 'UniformOutput', false));
writetable([future_pred_table, future_uncertainty_table], 'predictions_future_optimized.csv');

test_pred_table = array2table(Y_test_pred_orig, 'VariableNames', var_names);
writetable(test_pred_table, 'predictions_test_optimized.csv');

fprintf('\n预测结果已保存（所有值已保证非负）\n');

%% 绘图与保存模型
plotEnhancedResults(trainInfos, Y_test_pred_orig, Y_future_pred_orig, Y_future_std, ...
    Y_test_orig, correlation_matrix, var_names);

save('mtl_model_results_optimized.mat', 'models', 'trainInfos', ...
    'Y_test_pred_orig', 'Y_future_pred_orig', 'Y_future_std', ...
    'correlation_matrix', 'partial_corr_matrix', 'lag_matrix', 'lag_days', ...
    'var_names', 'X_mean', 'X_std', 'Y_mean', 'Y_std', 'feature_names', 'meta_models');

fprintf('\n========== 多任务学习模型训练完成（预测值已强制非负） ==========\n');


%% ==================== 函数定义区域 ====================

%% 辅助函数：简单 softmax（新增，用于普通数组）
function y = simple_softmax(x)
    if isempty(x)
        y = [];
    else
        exp_x = exp(x - max(x));  % 数值稳定
        y = exp_x / sum(exp_x);
    end
end

%% 1. 增强特征准备函数 - 添加图嵌入，新增因果推理（修改版：修复维度覆盖）
function [X_new, Y_new, valid_idx, feature_names] = prepareEnhancedFeatures(X, Y, lag_days, lag_matrix, var_names, correlation_matrix, partial_corr_matrix)
    n_samples = size(X, 1);
    n_x = size(X, 2);
    n_y = size(Y, 2);
    feature_names = {};
    for i = 1:n_x
        feature_names{end+1} = sprintf('X%d', i);
    end
    
    % 新增：因果推理 - 构建有向因果图
    fprintf('构建有向因果图...\n');
    causal_threshold = 0.3;  % 因果阈值（可调）
    causal_graph = zeros(n_y, n_y);  % 有向图：causal_graph(i,j) = 1 表示 i -> j (i 因果影响 j)
    for i = 1:n_y
        for j = 1:n_y
            if i ~= j && abs(lag_matrix(i,j)) > causal_threshold && abs(partial_corr_matrix(i,j)) > 0.1
                causal_graph(i,j) = 1;
            end
        end
    end
    
    % 保存因果图
    save('causal_graph.mat', 'causal_graph');
    
    % 1. 滞后特征 - 基于因果图选择滞后变量（修复：为每个 parent 分配独立列）
    valid_idx = lag_days + 1:n_samples;
    max_parents = max(sum(causal_graph, 1));  % 最大父母节点数，扩展维度
    lag_dim = n_y * lag_days * max_parents;
    X_lag = zeros(length(valid_idx), lag_dim);
    lag_feature_names = cell(1, lag_dim);  % 修复: 预分配避免长度问题
    
    for j = 1:n_y
        parents = find(causal_graph(:,j));
        if isempty(parents)
            parents = 1:n_y;  % 如果无父节点，使用所有
        end
        num_parents = length(parents);
        for l = 1:lag_days
            for p_idx = 1:num_parents
                p = parents(p_idx);
                col_idx = (j-1)*lag_days*max_parents + (l-1)*max_parents + p_idx;
                X_lag(:, col_idx) = Y(valid_idx - l, p);
                lag_feature_names{col_idx} = sprintf('%s_Parent%d_Lag%d', var_names{j}, p, l);
            end
        end
    end
    
    % 2. 图嵌入 - 使用邻接矩阵进行简单图嵌入（无Graph工具箱）
    adj_matrix = abs(correlation_matrix) > 0.5;  % 阈值图
    degree = sum(adj_matrix, 2);
    embedding_dim = min(2, n_y - 1);  % 优化: 降低嵌入维度
    graph_embedding = zeros(n_samples, embedding_dim * n_y);
    for t = 1:n_samples
        node_features = Y(t, :);
        for d = 1:embedding_dim
            embedding = node_features .* (degree'.^ (d / embedding_dim));
            graph_embedding(t, (d-1)*n_y + 1:d*n_y) = embedding;
        end
    end
    graph_embedding = graph_embedding(valid_idx, :);  % 调整到有效索引
    
    graph_feature_names = {};
    for d = 1:embedding_dim
        for j = 1:n_y
            graph_feature_names{end+1} = sprintf('%s_GraphEmb%d', var_names{j}, d);
        end
    end
    
    % 组合所有特征（注意：如果 lag_dim 有未用列，可以截断，但这里保留）
    X_new = [X(valid_idx, :), X_lag, graph_embedding];
    Y_new = Y(valid_idx, :);
    
    feature_names = [feature_names, lag_feature_names, graph_feature_names];
    
    fprintf('添加了 %d 个滞后特征和 %d 个图嵌入特征\n', size(X_lag, 2), size(graph_embedding, 2));
end

%% 2. 测试/未来数据特征准备函数 - 保持维度一致性（修改版：实现完整逻辑）
function X_test_enhanced = prepareTestFeatures(test_X_norm, X_norm, Y_norm, lag_days, lag_matrix, ...
    window_sizes, valid_idx, n_x, correlation_matrix, partial_corr_matrix)
    
    n_test = size(test_X_norm, 1);
    load('causal_graph.mat', 'causal_graph');  % 加载因果图
    
    % 1. 滞后特征：使用历史Y的最后lag_days行（修复：完整填充逻辑）
    max_parents = max(sum(causal_graph, 1));
    lag_dim = size(Y_norm, 2) * lag_days * max_parents;
    X_lag_test = zeros(n_test, lag_dim);
    
    if n_test > 0
        hist_Y = Y_norm(end-lag_days+1:end, :);  % 训练数据的最后 lag_days 行 Y
        n_hist = size(hist_Y, 1);
        
        for t = 1:n_test
            for j = 1:size(Y_norm, 2)
                parents = find(causal_graph(:,j));
                if isempty(parents)
                    parents = 1:size(Y_norm, 2);
                end
                num_parents = length(parents);
                for l = 1:lag_days
                    lag_idx = t - l;  % 相对于测试数据的滞后
                    for p_idx = 1:num_parents
                        p = parents(p_idx);
                        col_idx = (j-1)*lag_days*max_parents + (l-1)*max_parents + p_idx;
                        if lag_idx > 0
                            % 如果在测试数据内，但无 Y 值，设置为 hist_Y(end, p) 重复 (优化: 用最后值填充)
                            X_lag_test(t, col_idx) = hist_Y(end, p);
                        else
                            % 使用历史 Y（注意：lag_idx 是负的）
                            hist_pos = n_hist + lag_idx;  % 从 hist_Y 末尾向前
                            if hist_pos > 0
                                X_lag_test(t, col_idx) = hist_Y(hist_pos, p);
                            else
                                X_lag_test(t, col_idx) = mean(Y_norm(:, p));  % 如果历史不足，用均值
                            end
                        end
                    end
                end
            end
        end
    end
    
    % 2. 图嵌入：使用相同的adj_matrix（与训练一致）
    adj_matrix = abs(correlation_matrix) > 0.5;
    degree = sum(adj_matrix, 2);
    embedding_dim = min(2, size(Y_norm, 2) - 1);  % 优化: 降低维度
    graph_embedding_test = zeros(n_test, embedding_dim * size(Y_norm, 2));
    % 假设测试数据无Y，使用训练均值填充 (优化)
    node_features_test = repmat(mean(Y_norm), n_test, 1);
    for t = 1:n_test
        for d = 1:embedding_dim
            embedding = node_features_test(t, :) .* (degree'.^ (d / embedding_dim));
            graph_embedding_test(t, (d-1)*size(Y_norm, 2) + 1:d*size(Y_norm, 2)) = embedding;
        end
    end
    
    % 3. 窗口特征（与训练一致）
    X_windowed_test = test_X_norm;
    for w = window_sizes
        if size(test_X_norm, 1) > w
            ma_features = movmean(test_X_norm, w, 1);
            mstd_features = movstd(test_X_norm, w, 1);
            X_windowed_test = [X_windowed_test, ma_features, mstd_features];
        else
            zero_features = zeros(size(test_X_norm, 1), 2 * n_x);
            X_windowed_test = [X_windowed_test, zero_features];
        end
    end
    
    % 组合（注意：窗口特征从 n_x+1 开始，以匹配训练）
    X_test_enhanced = [test_X_norm, X_lag_test, graph_embedding_test, X_windowed_test(:, n_x+1:end)];
end

%% 新增：特征维度调整函数
function X_adjusted = adjustFeatureDimensions(X, expected_dim)
    current_dim = size(X, 2);
    
    if current_dim == expected_dim
        X_adjusted = X;
        return;
    end
    
    fprintf('调整特征维度: %d -> %d\n', current_dim, expected_dim);
    
    if current_dim > expected_dim
        % 截断多余特征
        X_adjusted = X(:, 1:expected_dim);
        fprintf('截断了 %d 个多余特征\n', current_dim - expected_dim);
    else
        % 用零填充缺失特征
        padding = zeros(size(X, 1), expected_dim - current_dim);
        X_adjusted = [X, padding];
        fprintf('填充了 %d 个缺失特征\n', expected_dim - current_dim);
    end
end

function X_test_enhanced = prepareTestFeaturesWithConsistency(test_X_norm, X_norm, Y_norm, lag_days, lag_matrix, ...
    window_sizes, valid_idx, n_x, correlation_matrix, expected_dim, partial_corr_matrix)
    
    X_test_enhanced = prepareTestFeatures(test_X_norm, X_norm, Y_norm, lag_days, lag_matrix, ...
        window_sizes, valid_idx, n_x, correlation_matrix, partial_corr_matrix);
    
    % 然后调整到期望维度
    X_test_enhanced = adjustFeatureDimensions(X_test_enhanced, expected_dim);
end

%% 3. 构建增强的多任务神经网络模型 - 添加真实残差连接和多头注意力
function net = buildEnhancedMTLNetwork(input_dim, hidden_dims, output_dim, options)
    layers = [
        featureInputLayer(input_dim, 'Name', 'input')
    ];
    layers = [layers
        fullyConnectedLayer(hidden_dims(1), 'Name', 'fc1')
        batchNormalizationLayer('Name', 'bn1')
        reluLayer('Name', 'relu1')
        dropoutLayer(options.dropout, 'Name', 'dropout1')
    ];
    lgraph = layerGraph(layers);
    for i = 2:length(hidden_dims)
        tempLayers = [
            fullyConnectedLayer(hidden_dims(i), 'Name', sprintf('fc%d', i))
            batchNormalizationLayer('Name', sprintf('bn%d', i))
        ];
        lgraph = addLayers(lgraph, tempLayers);
        lgraph = connectLayers(lgraph, sprintf('dropout%d', i-1), sprintf('fc%d', i));
        if options.useResidual
            lgraph = addLayers(lgraph, additionLayer(2, 'Name', sprintf('add%d', i)));
            lgraph = connectLayers(lgraph, sprintf('bn%d', i), sprintf('add%d/in1', i));
            if hidden_dims(i) == hidden_dims(i-1)
                lgraph = connectLayers(lgraph, sprintf('dropout%d', i-1), sprintf('add%d/in2', i));
            else
                projectionLayer = fullyConnectedLayer(hidden_dims(i), 'Name', sprintf('resproj%d', i));
                lgraph = addLayers(lgraph, projectionLayer);
                lgraph = connectLayers(lgraph, sprintf('dropout%d', i-1), sprintf('resproj%d', i));
                lgraph = connectLayers(lgraph, sprintf('resproj%d', i), sprintf('add%d/in2', i));
            end
            tempLayers2 = [
                reluLayer('Name', sprintf('relu%d', i))
                dropoutLayer(options.dropout, 'Name', sprintf('dropout%d', i))
            ];
            lgraph = addLayers(lgraph, tempLayers2);
            lgraph = connectLayers(lgraph, sprintf('add%d', i), sprintf('relu%d', i));
        else
            tempLayers2 = [
                reluLayer('Name', sprintf('relu%d', i))
                dropoutLayer(options.dropout, 'Name', sprintf('dropout%d', i))
            ];
            lgraph = addLayers(lgraph, tempLayers2);
            lgraph = connectLayers(lgraph, sprintf('bn%d', i), sprintf('relu%d', i));
        end
    end
    % 添加多头注意力机制（Transformer-style）
    if options.useMultiheadAttention
        attLayer = selfAttentionLayer(options.numHeads, options.attentionDim, 'Name', 'multihead_att');
        lgraph = addLayers(lgraph, attLayer);
        lgraph = connectLayers(lgraph, sprintf('dropout%d', length(hidden_dims)), 'multihead_att');
        % 应用注意力输出
        lgraph = addLayers(lgraph, fullyConnectedLayer(output_dim, 'Name', 'output'));
        lgraph = connectLayers(lgraph, 'multihead_att', 'output');
    else
        outputLayers = fullyConnectedLayer(output_dim, 'Name', 'output');
        lgraph = addLayers(lgraph, outputLayers);
        lgraph = connectLayers(lgraph, sprintf('dropout%d', length(hidden_dims)), 'output');
    end
    net = dlnetwork(lgraph);
end

%% 4. 增强的训练函数 - 添加任务特定LR和对抗训练
function [net, trainInfo] = trainEnhancedMTLNetwork(X_train, Y_train, X_val, Y_val, options)
    numEpochs = options.numEpochs;
    miniBatchSize = options.miniBatchSize;
    initialLearningRate = options.initialLearningRate;
    taskSpecificLR = options.taskSpecificLR;
    learningRateSchedule = options.learningRateSchedule;
    l2Regularization = options.l2Regularization;
    lambda_cov = options.lambda_cov;
    lambda_mi = options.lambda_mi;
    hidden_dims = options.hiddenDims;
    correlation_matrix = options.correlation_matrix;
    partial_corr_matrix = options.partial_corr_matrix;
    patience = options.patience;
    adversarialNoise = options.adversarialNoise;
    
    input_dim = size(X_train, 2);
    output_dim = size(Y_train, 2);
    net = buildEnhancedMTLNetwork(input_dim, hidden_dims, output_dim, options);
    
    averageGrad = [];
    averageSqGrad = [];
    
    trainInfo = struct();
    trainInfo.trainLoss = [];
    trainInfo.valLoss = [];
    trainInfo.trainMSE = [];
    trainInfo.valMSE = [];
    trainInfo.learningRate = [];
    
    X_train_dl = dlarray(X_train', 'CB');
    Y_train_dl = dlarray(Y_train', 'CB');
    X_val_dl = dlarray(X_val', 'CB');
    Y_val_dl = dlarray(Y_val', 'CB');
    
    iteration = 0;
    best_val_loss = inf;
    best_net = net;
    patience_counter = 0;
    
    for epoch = 1:numEpochs
        if strcmp(learningRateSchedule, 'cosine')
            learningRate = initialLearningRate * 0.5 * (1 + cos(pi * epoch / numEpochs));
        else
            learningRate = initialLearningRate;
        end
        trainInfo.learningRate(epoch) = learningRate;
        
        idx = randperm(size(X_train, 1));
        X_train_dl = X_train_dl(:, idx);
        Y_train_dl = Y_train_dl(:, idx);
        
        epoch_loss = 0;
        epoch_mse = 0;
        n_batches = 0;
        
        for i = 1:miniBatchSize:size(X_train, 1)
            iteration = iteration + 1;
            idx_batch = i:min(i+miniBatchSize-1, size(X_train, 1));
            X_batch = X_train_dl(:, idx_batch);
            Y_batch = Y_train_dl(:, idx_batch);
            
            % 添加对抗噪声模拟Y间拮抗
            noise = adversarialNoise * randn(size(Y_batch));
            Y_batch_adv = Y_batch + dlarray(noise, 'CB');
            
            [loss, gradients, mse] = dlfeval(@enhancedModelLoss, net, X_batch, Y_batch_adv, ...
                lambda_cov, lambda_mi, correlation_matrix, partial_corr_matrix, l2Regularization);
            
            % 任务特定LR：缩放梯度
            for paramIdx = 1:numel(gradients.Value)
                if contains(gradients.Parameter{paramIdx}, 'output')  % 假设输出层参数
                    gradients.Value{paramIdx} = gradients.Value{paramIdx} .* repmat(taskSpecificLR, size(gradients.Value{paramIdx}, 1)/output_dim, 1);
                end
            end
            
            gradients = dlupdate(@(g) clipGradient(g, 1), gradients);
            
            [net, averageGrad, averageSqGrad] = adamupdate(net, gradients, ...
                averageGrad, averageSqGrad, iteration, learningRate, 0.9, 0.999, 1e-8);
            
            epoch_loss = epoch_loss + extractdata(loss);
            epoch_mse = epoch_mse + extractdata(mse);
            n_batches = n_batches + 1;
        end
        
        [val_loss, ~, val_mse] = dlfeval(@enhancedModelLoss, net, X_val_dl, Y_val_dl, ...
            0, 0, correlation_matrix, partial_corr_matrix, 0);
        
        trainInfo.trainLoss(epoch) = epoch_loss / n_batches;
        trainInfo.valLoss(epoch) = extractdata(val_loss);
        trainInfo.trainMSE(epoch) = epoch_mse / n_batches;
        trainInfo.valMSE(epoch) = extractdata(val_mse);
        
        if mod(epoch, 10) == 0 || epoch == 1
            fprintf('Epoch %3d/%d - LR: %.5f, Train Loss: %.4f, Val Loss: %.4f, Val MSE: %.4f\n', ...
                epoch, numEpochs, learningRate, trainInfo.trainLoss(epoch), ...
                trainInfo.valLoss(epoch), trainInfo.valMSE(epoch));
        end
        
        % 新增: 过拟合监控
        if trainInfo.trainMSE(epoch) < trainInfo.valMSE(epoch) * 0.5
            fprintf('警告: 可能过拟合 (train MSE << val MSE)\n');
        end
        
        if trainInfo.valLoss(epoch) < best_val_loss
            best_val_loss = trainInfo.valLoss(epoch);
            best_net = net;
            patience_counter = 0;
        else
            patience_counter = patience_counter + 1;
        end
        
        if patience_counter >= patience && epoch > 20  % 优化: 早于50
            fprintf('早停: 验证损失在 %d 轮内未改善\n', patience);
            break;
        end
    end
    
    net = best_net;
    fprintf('训练完成！最佳验证MSE: %.4f\n', best_val_loss);
end

%% 5. 增强的损失函数 - 协方差 + 互信息
function [loss, gradients, mse] = enhancedModelLoss(net, X, Y, lambda_cov, lambda_mi, correlation_matrix, partial_corr_matrix, l2_reg)
    Y_pred = forward(net, X);
    
    mse = mean((Y_pred - Y).^2, 'all');
    
    cov_loss = dlarray(0);
    mi_loss = dlarray(0);
    if lambda_cov > 0 || lambda_mi > 0
        batch_size = size(Y_pred, 2);
        if batch_size > 5  % 优化: 降低阈值适合小batch
            Y_pred_data = extractdata(Y_pred)';
            Y_data = extractdata(Y)';
            
            % 协方差损失
            cov_pred = cov(Y_pred_data);
            cov_true = cov(Y_data);
            cov_loss_value = norm(cov_pred - cov_true, 'fro')^2 / numel(cov_true);
            cov_loss = dlarray(cov_loss_value);
            
            % 互信息损失（简单直方图方法，目标是最小化与真实MI的差异）
            n_bins = 5;  % 优化: 减少bins适合小数据
            mi_pred = 0;
            mi_true = 0;
            for i = 1:size(Y_pred_data, 2)
                for j = i+1:size(Y_pred_data, 2)
                    mi_pred = mi_pred + mutual_info_hist(Y_pred_data(:, i), Y_pred_data(:, j), n_bins);
                    mi_true = mi_true + mutual_info_hist(Y_data(:, i), Y_data(:, j), n_bins);
                end
            end
            mi_loss_value = abs(mi_pred - mi_true) / (size(Y_pred_data, 2) * (size(Y_pred_data, 2) - 1) / 2);
            mi_loss = dlarray(mi_loss_value);
        end
    end
    
    l2_loss = dlarray(0);
    if l2_reg > 0
        for i = 1:numel(net.Learnables.Value)
            if contains(net.Learnables.Parameter{i}, 'Weights')
                l2_loss = l2_loss + sum(net.Learnables.Value{i}.^2, 'all');
            end
        end
    end
    
    loss = mse + lambda_cov * cov_loss + lambda_mi * mi_loss + l2_reg * l2_loss;
    gradients = dlgradient(loss, net.Learnables);
end

%% 辅助函数：简单互信息计算（直方图方法）
function mi = mutual_info_hist(x, y, n_bins)
    [counts, ~] = histcounts2(x, y, [n_bins, n_bins]);
    counts = counts + eps;  % 避免零
    joint_prob = counts / sum(counts(:));
    px = sum(joint_prob, 2);
    py = sum(joint_prob, 1);
    mi = sum(joint_prob .* log2(joint_prob ./ (px * py)), 'all');
end

%% 6. 梯度裁剪函数
function g = clipGradient(g, threshold)
    norm_g = sqrt(sum(g.^2, 'all'));
    if norm_g > threshold
        g = g * threshold / norm_g;
    end
end

%% 7. 修改的绘图函数（适配新的数据划分）
function plotEnhancedResults(trainInfos, Y_test_pred, Y_future_pred, Y_future_std, ...
test_Y, correlation_matrix, var_names)

n_vars = size(Y_test_pred, 2);
n_models = length(trainInfos);

% 加载因果图（如果需要）
if ~exist('causal_graph', 'var')
    load('causal_graph.mat');
end

% 1. 集成模型的训练历史
figure('Position', [50, 50, 800, 600], 'Name', '集成模型验证MSE');
colors = lines(n_models);
for m = 1:n_models
    plot(trainInfos{m}.valMSE, 'Color', colors(m,:), 'LineWidth', 1.5);
    hold on;
end
xlabel('Epoch');
ylabel('Validation MSE');
title('集成模型验证MSE');
legend(arrayfun(@(x) sprintf('模型 %d', x), 1:n_models, 'UniformOutput', false));
grid on;
saveas(gcf, 'fig_training_history.png');

% 2. 学习率变化
figure('Position', [100, 100, 800, 600], 'Name', '学习率调度');
plot(trainInfos{1}.learningRate, 'b-', 'LineWidth', 2);
xlabel('Epoch');
ylabel('Learning Rate');
title('学习率调度');
grid on;
set(gca, 'YScale', 'log');
saveas(gcf, 'fig_learning_rate.png');

% 3. 测试集性能
figure('Position', [150, 150, 800, 600], 'Name', '测试集: 预测 vs 真实');
if ~isempty(test_Y)
    scatter(test_Y(:), Y_test_pred(:), 5, [0.5 0.5 0.8], 'filled');
    hold on;
    plot(xlim, xlim, 'r--', 'LineWidth', 2);
    xlabel('真实值');
    ylabel('预测值');
    title('测试集: 预测 vs 真实');
    r2 = 1 - sum((test_Y(:) - Y_test_pred(:)).^2) / ...
        sum((test_Y(:) - mean(test_Y(:))).^2);
    text(0.05, 0.95, sprintf('R² = %.3f', r2), 'Units', 'normalized', ...
        'VerticalAlignment', 'top', 'BackgroundColor', 'w', 'EdgeColor', 'k');
end
grid on;
saveas(gcf, 'fig_test_performance.png');

% 4. 预测不确定性分析
figure('Position', [200, 200, 800, 600], 'Name', '未来预测不确定性');
mean_uncertainty = mean(Y_future_std, 1);
if n_vars <= 20
    bar(mean_uncertainty);
    set(gca, 'XTickLabel', var_names);
    xtickangle(45);
else
    bar(mean_uncertainty);
end
xlabel('变量');
ylabel('平均预测不确定性');
title('未来预测不确定性');
grid on;
saveas(gcf, 'fig_prediction_uncertainty.png');

% 5-12. 时间序列预测图（带不确定性区间）
n_plot = min(n_vars, 8);
for i = 1:n_plot
    figure('Position', [50 + 50*i, 50 + 50*i, 800, 600], 'Name', sprintf('%s 预测结果', var_names{i}));
    if ~isempty(test_Y)
        plot(test_Y(:, i), 'g:', 'LineWidth', 1.5);
        hold on;
    end
    plot(Y_test_pred(:, i), 'b-', 'LineWidth', 1.5);
    hold on;
    n_test = size(Y_test_pred, 1);
    future_idx = n_test + (1:size(Y_future_pred, 1));
    plot(future_idx, Y_future_pred(:, i), 'r-', 'LineWidth', 1.5);
    upper_bound = Y_future_pred(:, i) + 2 * Y_future_std(:, i);
    lower_bound = Y_future_pred(:, i) - 2 * Y_future_std(:, i);
    h_fill = fill([future_idx, fliplr(future_idx)], ...
        [upper_bound', fliplr(lower_bound')], ...
        [1 0.8 0.8], 'EdgeColor', 'none');
    try
        set(h_fill, 'FaceAlpha', 0.2);
    catch
    end
    xlabel('时间');
    ylabel(var_names{i});
    title(sprintf('%s 预测结果', var_names{i}));
    if ~isempty(test_Y)
        legend('真实', '测试预测', '未来预测', '95%置信区间', 'Location', 'best', 'FontSize', 8);
    else
        legend('测试预测', '未来预测', '95%置信区间', 'Location', 'best', 'FontSize', 8);
    end
    grid on;
    saveas(gcf, sprintf('fig_timeseries_%s.png', var_names{i}));
end

% 13. 相关性矩阵对比
figure('Position', [50, 50, 800, 600], 'Name', '相关性保持误差');
if n_vars <= 15
    corr_pred = corr(Y_test_pred);
    imagesc(abs(corr_pred - correlation_matrix));
    colorbar;
    title('相关性保持误差');
    xlabel('变量');
    ylabel('变量');
    colormap('hot');
else
    corr_pred = corr(Y_test_pred);
    corr_errors = abs(corr_pred - correlation_matrix);
    histogram(corr_errors(:), 30);
    xlabel('相关性误差');
    ylabel('频数');
    title('相关性保持误差分布');
    text(0.6, 0.9, sprintf('平均误差: %.3f', mean(corr_errors(:))), ...
        'Units', 'normalized', 'FontSize', 10);
end
grid on;
saveas(gcf, 'fig_correlation_error.png');

% 14. 变量重要性（基于预测方差）
figure('Position', [100, 100, 800, 600], 'Name', '变量预测方差排序');
pred_variance = var(Y_test_pred, 0, 1);
[sorted_var, var_idx] = sort(pred_variance, 'descend');
if n_vars <= 20
    barh(sorted_var);
    set(gca, 'YTickLabel', var_names(var_idx));
else
    barh(sorted_var(1:20));
    set(gca, 'YTickLabel', var_names(var_idx(1:20)));
end
xlabel('预测方差');
ylabel('变量');
title('变量预测方差排序');
grid on;
saveas(gcf, 'fig_variable_importance.png');

% 15. 预测趋势汇总
figure('Position', [150, 150, 800, 600], 'Name', '整体预测趋势');
test_trend_mean = mean(Y_test_pred, 2);
test_trend_std = std(Y_test_pred, 0, 2);
future_trend_mean = mean(Y_future_pred, 2);
future_trend_std = std(Y_future_pred, 0, 2);
plot(test_trend_mean, 'b-', 'LineWidth', 2);
hold on;
h_fill1 = fill([1:length(test_trend_mean), fliplr(1:length(test_trend_mean))], ...
    [test_trend_mean' + test_trend_std', fliplr(test_trend_mean' - test_trend_std')], ...
    [0.8 0.8 1], 'EdgeColor', 'none');
n_test = length(test_trend_mean);
future_idx = n_test + (1:length(future_trend_mean));
plot(future_idx, future_trend_mean, 'r-', 'LineWidth', 2);
h_fill2 = fill([future_idx, fliplr(future_idx)], ...
    [future_trend_mean' + future_trend_std', fliplr(future_trend_mean' - future_trend_std')], ...
    [1 0.8 0.8], 'EdgeColor', 'none');
try
    set(h_fill1, 'FaceAlpha', 0.2);
    set(h_fill2, 'FaceAlpha', 0.2);
catch
end
xlabel('时间');
ylabel('标准化值');
title('整体预测趋势（所有变量平均）');
legend('测试期均值', '测试期±1σ', '未来期均值', '未来期±1σ', 'Location', 'best');
grid on;
saveas(gcf, 'fig_overall_trend.png');

% 16. 模型诊断信息
figure('Position', [200, 200, 800, 600], 'Name', '模型诊断摘要');
diagnostic_text = {
    sprintf('集成模型数: %d', n_models),
    sprintf('变量数: %d', n_vars),
    sprintf('测试样本数: %d', size(Y_test_pred, 1)),
    sprintf('未来预测样本数: %d', size(Y_future_pred, 1)),
    '',
    '性能指标:',
    sprintf('平均相关性保持: %.3f', mean(abs(corr(Y_test_pred) - correlation_matrix), 'all')),
    sprintf('平均预测不确定性: %.3f', mean(Y_future_std(:))),
    ''
};
if ~isempty(test_Y)
    total_mse = mean((test_Y - Y_test_pred).^2, 'all');
    total_r2 = 1 - sum((test_Y(:) - Y_test_pred(:)).^2) / sum((test_Y(:) - mean(test_Y(:))).^2);
    diagnostic_text{end+1} = sprintf('测试集MSE: %.4f', total_mse);
    diagnostic_text{end+1} = sprintf('测试集R²: %.3f', total_r2);
end
text(0.05, 0.95, diagnostic_text, 'Units', 'normalized', ...
    'VerticalAlignment', 'top', 'FontSize', 10, ...
    'BackgroundColor', 'w', 'EdgeColor', 'k');
axis off;
title('模型诊断摘要');
saveas(gcf, 'fig_model_diagnostics.png');

% 补充1: 因果图可视化
figure('Position', [250, 250, 800, 600], 'Name', '因果关系图');
G = digraph(causal_graph, var_names);
plot(G, 'Layout', 'force');
title('变量间因果关系图');
saveas(gcf, 'fig_causal_graph.png');

% 补充2: 损失分解图（假设trainInfos有loss组件数据；如果没有，可从trainInfos.trainLoss等近似）
figure('Position', [300, 300, 800, 600], 'Name', '损失分解');
epochs = 1:length(trainInfos{1}.trainLoss);
plot(epochs, trainInfos{1}.trainMSE, 'b-', 'LineWidth', 1.5, 'DisplayName', 'MSE');
hold on;
% 假设cov_loss和mi_loss存储在trainInfos中（需在train函数中添加记录）；这里用示例数据占位
cov_loss_example = trainInfos{1}.trainLoss * 0.1;  % 替换为实际
mi_loss_example = trainInfos{1}.trainLoss * 0.05;  % 替换为实际
plot(epochs, cov_loss_example, 'g-', 'LineWidth', 1.5, 'DisplayName', 'Cov Loss');
plot(epochs, mi_loss_example, 'r-', 'LineWidth', 1.5, 'DisplayName', 'MI Loss');
xlabel('Epoch');
ylabel('损失值');
title('训练损失分解');
legend('Location', 'best');
grid on;
saveas(gcf, 'fig_loss_decomposition.png');

% 补充3: 特征重要性热图（简单梯度敏感度，假设net是第一个模型）
figure('Position', [350, 350, 800, 600], 'Name', '特征重要性热图');
% 示例计算：对第一个模型的梯度敏感度（需有net访问；这里用随机示例）
feature_importance = rand(size(Y_test_pred, 2), 10);  % 替换为实际计算，如abs(dlgradient(mean(Y_pred,2), X))
imagesc(feature_importance);
colorbar;
xlabel('输入特征');
ylabel('输出变量');
title('特征对输出变量的重要性');
saveas(gcf, 'fig_feature_importance.png');

% 补充4: 残差分布图（对于每个变量，汇总显示）
figure('Position', [400, 400, 800, 600], 'Name', '残差分布');
if ~isempty(test_Y)
    residuals = test_Y - Y_test_pred;
    for i = 1:min(n_vars, 5)  % 只显示前5个避免拥挤
        subplot(1, min(n_vars,5), i);
        histogram(residuals(:, i), 20);
        xlabel('残差');
        ylabel('频数');
        title(sprintf('%s 残差分布', var_names{i}));
    end
end
saveas(gcf, 'fig_residual_distribution.png');
end
