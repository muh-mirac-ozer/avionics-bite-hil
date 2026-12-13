function sil_fdir_simulation()
% SIL_FDIR_SIMULATION  Software-in-the-Loop (SIL) thermal, actuator, and FDIR simulation
% Compatible with MATLAB R2021a.
% Reads kinematic parameters from ../02_cad_ansys/geometry_kinematics.json
% and checks ../02_cad_ansys/ansys_thermal_results.csv (falls back explicitly
% to NOMINAL_DEFAULT_PARAMS if CFD thermal outputs are not yet populated).
%
% FDIR rules mirror bite_hil_node.ino:
%   - Symmetric N_clr = 3 normal-band clearing for TEMP_BIAS, TEMP_STUCK, GAS_DRIFT
%   - FAULT_SERVO_JAM remains latched until CMD:REARM
%   - MQ-135 processed via algebraic R_L cancellation:
%     r_g = R_s/R_0 = (V_cc/V_out - 1) / (V_cc/V_0 - 1), no ppm conversion

    clc;
    fprintf('=== avionics-bite-hil: MATLAB R2021a SIL Simulation ===\n');

    script_dir = fileparts(mfilename('fullpath'));
    cad_dir = fullfile(script_dir, '..', '02_cad_ansys');
    fig_dir = fullfile(script_dir, 'figures');
    if ~exist(fig_dir, 'dir')
        mkdir(fig_dir);
    end

    % 1. Load CAD kinematic parameters
    kin_file = fullfile(cad_dir, 'geometry_kinematics.json');
    kin = jsondecode(fileread(kin_file));
    M_cm = kin.analytical_formula.M_mm / 10.0;
    K_cm = kin.analytical_formula.K_mm / 10.0;
    alpha_deg = kin.analytical_formula.alpha_deg;
    fprintf('Loaded kinematics: d(theta) = %.2f - %.2f * tan(theta - %.1f deg) [cm]\n', ...
        M_cm, K_cm, alpha_deg);

    % 2. Check SimScale OpenFOAM CHT CSV (priority 1) or legacy ANSYS CSV (priority 2)
    simscale_csv = fullfile(cad_dir, 'simscale_openfoam', 'simscale_thermal_results.csv');
    ansys_csv = fullfile(cad_dir, 'ansys_thermal_results.csv');
    param_source = 'NOMINAL_DEFAULT_PARAMS';
    T_amb = 25.0;          % Ambient air temperature [C]
    Q_lru = 15.0;          % Representative LRU heat dissipation [W]
    R_th_closed = 2.40;    % Nominal R_th at 0 deg [K/W] (nominal baseline)
    R_th_open   = 0.95;    % Nominal R_th at 90 deg [K/W] (nominal baseline)
    tau_th_nom  = 110.0;   % Nominal thermal time constant [s] (nominal baseline)
    angle_grid  = [0.0; 90.0];
    R_th_grid   = [R_th_closed; R_th_open];
    has_multi_angle_cht = false;

    candidate_files = {simscale_csv, 'OPENFOAM_CHT_CSV'; ansys_csv, 'ANSYS_2022R2_CSV'};
    for idx_c = 1:size(candidate_files, 1)
        c_file = candidate_files{idx_c, 1};
        c_tag  = candidate_files{idx_c, 2};
        if exist(c_file, 'file')
            tbl = readtable(c_file);
            if height(tbl) >= 2 && isnumeric(tbl.T_max_lru_C) && ~any(isnan(tbl.T_max_lru_C))
                param_source = c_tag;
                R_th_vals = (tbl.T_max_lru_C - T_amb) ./ Q_lru;
                angle_grid = tbl.flap_angle_deg;
                R_th_grid  = R_th_vals;
                has_multi_angle_cht = (height(tbl) >= 3);
                R_th_closed = R_th_vals(1);
                R_th_open = R_th_vals(end);
                if any(strcmp(tbl.Properties.VariableNames, 'tau_thermal_s')) && isnumeric(tbl.tau_thermal_s) && ~any(isnan(tbl.tau_thermal_s))
                    tau_th_nom = mean(tbl.tau_thermal_s);
                end
                break;
            end
        end
    end
    fprintf('Thermal Parameter Source: %s\n', param_source);

    % 3. Simulation Horizon & Fault Schedule (180 s at 10 Hz, dt = 0.1 s)
    dt = 0.1;
    T_end = 180.0;
    t = (0:dt:T_end)';
    N = length(t);

    % Fault bitmask constants matching bite_hil_node.ino
    BIT_TEMP_BIAS  = uint8(1);
    BIT_TEMP_STUCK = uint8(2);
    BIT_GAS_DRIFT  = uint8(4);
    BIT_SERVO_JAM  = uint8(8);
    N_CLR = 3;

    % Preallocate arrays
    temp_true  = zeros(N, 1);
    temp_meas  = zeros(N, 1);
    hum_meas   = zeros(N, 1);
    mq_adc     = zeros(N, 1);
    rs_r0      = zeros(N, 1);
    theta_cmd  = zeros(N, 1);
    theta_act  = zeros(N, 1);
    dist_cm    = zeros(N, 1);
    d_exp_cm   = zeros(N, 1);
    servo_en   = ones(N, 1);
    fault_mask = zeros(N, 1, 'uint8');
    gt_fault   = zeros(N, 1, 'uint8');

    % State initialization
    T_state = 25.0;
    theta_phys = 30.0;
    rng(42);  % Deterministic noise seed for reproducible SIL baseline

    % Firmware-mirror FDIR states
    temp_ema = 25.0;
    temp_slope = 0.0;
    temp_bias_cnt = 0;
    temp_bias_clr_cnt = 0;
    temp_stuck_cnt = 0;
    temp_stuck_clr_cnt = 0;
    gas_drift_cnt = 0;
    gas_drift_clr_cnt = 0;
    jam_cnt = 0;
    jam_latched = false;
    prev_dht_t = 25.0;
    prev_dht_h = 45.0;
    stuck_t = 25.0;
    stuck_h = 45.0;
    last_dht_t = 25.0;
    last_dht_h = 45.0;
    last_cmd_change_time = -10.0;
    prev_cmd = 30.0;
    cur_mask = uint8(0);

    % MQ-135 clean-air baseline divider ratio (V_cc / V_0 - 1)
    v0 = (256.0 / 1023.0) * 5.0;
    mq_v0_ratio = (5.0 / v0) - 1.0;

    for k = 1:N
        tk = t(k);

        % Scheduled setpoint profile
        if tk < 10.0
            cmd = 30.0;
        elseif tk < 60.0
            cmd = 60.0;
        elseif tk < 110.0
            cmd = 45.0;
        elseif tk < 155.0
            cmd = 60.0;
        elseif tk < 160.0
            cmd = 30.0;
        else
            cmd = 65.0;  % Step during SERVO_JAM window
        end
        if cmd ~= prev_cmd
            last_cmd_change_time = tk;
            prev_cmd = cmd;
            jam_cnt = 0;
        end
        theta_cmd(k) = cmd;

        % Ground-truth fault injection windows
        inj_bias  = (tk >= 30.0 && tk < 60.0);
        inj_stuck = (tk >= 80.0 && tk < 110.0);
        inj_gas   = (tk >= 130.0 && tk < 155.0);
        inj_jam   = (tk >= 160.0);

        gt_m = uint8(0);
        if inj_bias,  gt_m = bitor(gt_m, BIT_TEMP_BIAS);  end
        if inj_stuck, gt_m = bitor(gt_m, BIT_TEMP_STUCK); end
        if inj_gas,   gt_m = bitor(gt_m, BIT_GAS_DRIFT);  end
        if inj_jam,   gt_m = bitor(gt_m, BIT_SERVO_JAM);  end
        gt_fault(k) = gt_m;

        % Actuator dynamics (1st-order servo lag unless jammed or detached)
        if ~jam_latched && ~inj_jam
            tau_servo = 0.08;
            theta_phys = theta_phys + (dt / tau_servo) * (cmd - theta_phys);
        end
        theta_act(k) = theta_phys;

        % 1st-order Compartment Thermal ODE
        if has_multi_angle_cht
            R_th_eff = interp1(angle_grid, R_th_grid, max(0.0, min(90.0, theta_phys)), 'pchip');
        else
            frac_open = max(0.0, min(1.0, theta_phys / 90.0));
            R_th_eff = R_th_closed - (R_th_closed - R_th_open) * frac_open;
        end
        T_ss = T_amb + Q_lru * R_th_eff;
        T_state = T_state + (dt / tau_th_nom) * (T_ss - T_state);
        temp_true(k) = T_state;

        % DHT11 0.5 Hz sample-and-hold (every 20 samples = 2.0 s)
        if mod(k - 1, 20) == 0
            raw_t = round(T_state + 0.25 * randn());
            raw_h = round(45.0 - 0.1 * (T_state - 25.0) + 0.4 * randn());
            if inj_stuck
                if tk < 80.5
                    stuck_t = raw_t;
                    stuck_h = raw_h;
                end
                last_dht_t = stuck_t;
                last_dht_h = stuck_h;
            else
                last_dht_t = raw_t + 8.5 * double(inj_bias);
                last_dht_h = raw_h;
            end

            % Rule 1: FAULT_TEMP_BIAS (N_set = 3, symmetric N_clr = 3)
            if abs(last_dht_t - temp_ema) > 5.0 || last_dht_t > 60.0 || last_dht_t < -5.0
                temp_bias_cnt = temp_bias_cnt + 1;
                temp_bias_clr_cnt = 0;
                temp_ema = temp_ema + temp_slope;
                temp_slope = temp_slope * 0.90;
            else
                temp_bias_cnt = 0;
                temp_bias_clr_cnt = temp_bias_clr_cnt + 1;
                if temp_bias_clr_cnt >= N_CLR
                    cur_mask = bitand(cur_mask, bitcmp(BIT_TEMP_BIAS, 'uint8'));
                end
                if ~inj_stuck
                    prev_ema = temp_ema;
                    temp_ema = 0.70 * temp_ema + 0.30 * last_dht_t;
                    delta_ema = max(-0.30, min(0.30, temp_ema - prev_ema));
                    temp_slope = 0.80 * temp_slope + 0.20 * delta_ema;
                end
            end
            if temp_bias_cnt >= 3
                cur_mask = bitor(cur_mask, BIT_TEMP_BIAS);
            end

            % Rule 2: FAULT_TEMP_STUCK (N_set = 6, symmetric N_clr = 3)
            if abs(last_dht_t - prev_dht_t) < 0.01 && abs(last_dht_h - prev_dht_h) < 0.01
                temp_stuck_cnt = temp_stuck_cnt + 1;
            else
                temp_stuck_cnt = 0;
            end
            if temp_stuck_cnt >= 6
                temp_stuck_clr_cnt = 0;
                cur_mask = bitor(cur_mask, BIT_TEMP_STUCK);
            else
                temp_stuck_clr_cnt = temp_stuck_clr_cnt + 1;
                if temp_stuck_clr_cnt >= N_CLR
                    cur_mask = bitand(cur_mask, bitcmp(BIT_TEMP_STUCK, 'uint8'));
                end
            end
            prev_dht_t = last_dht_t;
            prev_dht_h = last_dht_h;
        end
        temp_meas(k) = last_dht_t;
        hum_meas(k)  = last_dht_h;

        % MQ-135 Gas Sensor (180 s preheat baseline, R_L-canceled r_g, NO ppm)
        adc_base = 256.0 + 3.0 * randn();
        if inj_gas
            adc_val = min(1000.0, adc_base + 350.0);
        else
            adc_val = max(10.0, min(1000.0, adc_base));
        end
        mq_adc(k) = round(adc_val);
        v_out = (mq_adc(k) / 1023.0) * 5.0;
        rs_r0(k) = ((5.0 / v_out) - 1.0) / mq_v0_ratio;

        if rs_r0(k) < 0.65
            gas_drift_cnt = gas_drift_cnt + 1;
            gas_drift_clr_cnt = 0;
        else
            gas_drift_cnt = 0;
            gas_drift_clr_cnt = gas_drift_clr_cnt + 1;
            if gas_drift_clr_cnt >= N_CLR
                cur_mask = bitand(cur_mask, bitcmp(BIT_GAS_DRIFT, 'uint8'));
            end
        end
        if gas_drift_cnt >= 3
            cur_mask = bitor(cur_mask, BIT_GAS_DRIFT);
        end

        % HC-SR04 Ultrasonic Measurement & USB-Safe Jam Detection (Latched until CMD:REARM)
        d_true = M_cm - K_cm * tand(theta_phys - alpha_deg);
        dist_cm(k) = d_true + 0.08 * randn();
        d_exp_cm(k) = M_cm - K_cm * tand(cmd - alpha_deg);

        if ~jam_latched && (tk - last_cmd_change_time) >= 0.20
            if abs(dist_cm(k) - d_exp_cm(k)) > 1.20
                jam_cnt = jam_cnt + 1;
                if jam_cnt >= 3
                    jam_latched = true;
                    cur_mask = bitor(cur_mask, BIT_SERVO_JAM);
                end
            else
                jam_cnt = 0;
            end
        end
        servo_en(k) = double(~jam_latched);
        fault_mask(k) = cur_mask;
    end

    % 4. Verify healthy post-recovery windows equal 0
    w1_idx = (t >= 66.0 & t < 80.0);
    w2_idx = (t >= 116.0 & t < 130.0);
    w3_idx = (t >= 155.5 & t < 160.0);
    max_w1 = max(fault_mask(w1_idx));
    max_w2 = max(fault_mask(w2_idx));
    max_w3 = max(fault_mask(w3_idx));
    fprintf('Healthy-window max fault_mask: [66..80s]=%d, [116..130s]=%d, [155.5..160s]=%d\n', ...
        max_w1, max_w2, max_w3);
    assert(max_w1 == 0 && max_w2 == 0 && max_w3 == 0, 'Healthy recovery windows must have fault_mask == 0!');

    % 5. Write SIL CSV matching HIL telemetry schema (+ gt_fault_mask)
    sil_csv = fullfile(script_dir, 'sil_baseline_output.csv');
    fid = fopen(sil_csv, 'w');
    fprintf(fid, 't_ms,temp_c,hum_pct,mq_adc,rs_r0,dist_cm,d_exp_cm,pir,servo_cmd,servo_en,fault_mask,loop_us,gt_fault_mask\n');
    for k = 1:N
        fprintf(fid, '%d,%.1f,%.1f,%d,%.3f,%.2f,%.2f,0,%d,%d,%d,0,%d\n', ...
            round(t(k) * 1000.0), temp_meas(k), hum_meas(k), mq_adc(k), ...
            rs_r0(k), dist_cm(k), d_exp_cm(k), round(theta_cmd(k)), ...
            servo_en(k), fault_mask(k), gt_fault(k));
    end
    fclose(fid);
    fprintf('Wrote %s\n', sil_csv);

    % 6. Save SIL Summary JSON
    summary = struct();
    summary.parameter_source = param_source;
    summary.duration_s = T_end;
    summary.sample_rate_hz = 1.0 / dt;
    summary.max_true_temp_C = max(temp_true);
    summary.healthy_window_max_mask = struct('w66_80', double(max_w1), 'w116_130', double(max_w2), 'w155_160', double(max_w3));
    summary.servo_jam_detached_s = t(find(servo_en == 0, 1, 'first'));
    sum_json = fullfile(script_dir, 'sil_summary.json');
    fid_j = fopen(sum_json, 'w');
    fprintf(fid_j, '%s\n', jsonencode(summary));
    fclose(fid_j);

    % 7. Publication-Quality 300 DPI Figures (non-overlapping legends & labels)
    if strcmp(param_source, 'OPENFOAM_CHT_CSV')
        note_str = 'OpenFOAM CHT Calibrated';
    elseif strcmp(param_source, 'ANSYS_2022R2_CSV')
        note_str = 'ANSYS 2022 R2 Calibrated';
    else
        note_str = 'Nominal Uncalibrated Plant Model';
    end

    % Figure 1: Thermal & MQ-135 Gas Response
    fig1 = figure('Visible', 'off', 'Units', 'inches', 'Position', [1 1 7.4 5.8], 'Color', 'w');
    tl1 = tiledlayout(2, 1, 'TileSpacing', 'compact', 'Padding', 'compact');
    title(tl1, ['SIL Thermal & MQ-135 Channel Response — ' note_str], ...
        'FontName', 'Times New Roman', 'FontSize', 11, 'FontWeight', 'bold');

    ax1 = nexttile(tl1);
    plot(ax1, t, temp_true, 'b-', 'LineWidth', 1.4); hold(ax1, 'on');
    stairs(ax1, t, temp_meas, 'r--', 'LineWidth', 1.2);
    grid(ax1, 'on');
    ylabel(ax1, 'Temperature (^{\circ}C)', 'FontName', 'Times New Roman', 'FontSize', 10);
    xlim(ax1, [0 T_end]);
    ylim(ax1, [20 52]);
    lg1 = legend(ax1, 'True Compartment T', 'DHT11 + Fault Injection', ...
        'Location', 'northoutside', 'Orientation', 'horizontal');
    set(lg1, 'FontName', 'Times New Roman', 'FontSize', 9, 'Box', 'off');

    ax2 = nexttile(tl1);
    plot(ax2, t, rs_r0, 'k-', 'LineWidth', 1.3); hold(ax2, 'on');
    yline(ax2, 0.65, 'r--', 'LineWidth', 1.2);
    text(ax2, 10.0, 0.73, 'Threshold R_s/R_0 = 0.65', ...
        'Color', [0.8 0 0], 'FontName', 'Times New Roman', 'FontSize', 9, 'FontWeight', 'bold');
    grid(ax2, 'on');
    xlabel(ax2, 'Time (s)', 'FontName', 'Times New Roman', 'FontSize', 10);
    ylabel(ax2, 'MQ-135 Ratio R_s / R_0 (-)', 'FontName', 'Times New Roman', 'FontSize', 10);
    xlim(ax2, [0 T_end]);
    ylim(ax2, [0 1.25]);

    print(fig1, fullfile(fig_dir, 'fig_sil_thermal_and_gas.png'), '-dpng', '-r300');
    print(fig1, fullfile(script_dir, 'fig_sil_thermal_and_gas.png'), '-dpng', '-r300');
    close(fig1);

    % Figure 2: Ultrasonic Flap Distance, Servo Detach & FDIR Bitmask
    fig2 = figure('Visible', 'off', 'Units', 'inches', 'Position', [1 1 7.4 5.8], 'Color', 'w');
    tl2 = tiledlayout(2, 1, 'TileSpacing', 'compact', 'Padding', 'compact');
    title(tl2, ['SIL Ultrasonic Flap Kinematics & USB-Safe Detach — ' note_str], ...
        'FontName', 'Times New Roman', 'FontSize', 11, 'FontWeight', 'bold');

    ax3 = nexttile(tl2);
    plot(ax3, t, d_exp_cm, 'b-', 'LineWidth', 1.4); hold(ax3, 'on');
    plot(ax3, t, dist_cm, 'r-.', 'LineWidth', 1.2);
    grid(ax3, 'on');
    ylabel(ax3, 'Flap Distance (cm)', 'FontName', 'Times New Roman', 'FontSize', 10);
    xlim(ax3, [0 T_end]);
    ylim(ax3, [5.0 8.2]);
    lg3 = legend(ax3, 'Expected d(\theta_{cmd})', 'HC-SR04 Measured d_{meas}', ...
        'Location', 'northoutside', 'Orientation', 'horizontal');
    set(lg3, 'FontName', 'Times New Roman', 'FontSize', 9, 'Box', 'off');

    ax4 = nexttile(tl2);
    yyaxis(ax4, 'left');
    p_mask = stairs(ax4, t, double(fault_mask), 'k-', 'LineWidth', 1.4);
    ylabel(ax4, 'FDIR Fault Bitmask (dec)', 'FontName', 'Times New Roman', 'FontSize', 10);
    ylim(ax4, [-0.5 11.5]);
    ax4.YColor = [0 0 0];
    yyaxis(ax4, 'right');
    p_en = stairs(ax4, t, servo_en, 'Color', [0 0.55 0], 'LineStyle', '--', 'LineWidth', 1.4);
    ylabel(ax4, 'Servo Power Enable (0/1)', 'FontName', 'Times New Roman', 'FontSize', 10);
    ylim(ax4, [-0.15 1.30]);
    ax4.YColor = [0 0.45 0];
    grid(ax4, 'on');
    xlabel(ax4, 'Time (s)', 'FontName', 'Times New Roman', 'FontSize', 10);
    xlim(ax4, [0 T_end]);
    lg4 = legend(ax4, [p_mask p_en], {'FDIR fault\_mask', 'servo\_en (USB 5V)'}, ...
        'Location', 'northoutside', 'Orientation', 'horizontal');
    set(lg4, 'FontName', 'Times New Roman', 'FontSize', 9, 'Box', 'off');

    print(fig2, fullfile(fig_dir, 'fig_sil_actuator_jam_and_fdir.png'), '-dpng', '-r300');
    print(fig2, fullfile(script_dir, 'fig_sil_actuator_jam_and_fdir.png'), '-dpng', '-r300');
    close(fig2);

    fprintf('Saved 300 DPI SIL figures to %s and %s\n', fig_dir, script_dir);
end
