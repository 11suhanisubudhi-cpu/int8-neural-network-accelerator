module mnist_accelerator_b (
    input wire clk,
    input wire rst,
    input wire start,
    input wire signed [7:0] pixel_data,

    output reg [9:0] pixel_address,
    output reg result_valid,
    output reg [3:0] result_neuron,
    output reg signed [31:0] result_data,
    output reg done
);

    // State machine
    localparam IDLE = 3'd0;
    localparam LAYER1 = 3'd1;
    localparam LAYER2 = 3'd2;
    localparam EMIT = 3'd3;
    localparam FINISHED = 3'd4;

    reg [2:0] state;

    // Shared model memories
    reg signed [7:0] weights1 [0:50175];
    reg signed [31:0] biases1 [0:63];

    reg signed [7:0] weights2 [0:639];
    reg signed [31:0] biases2 [0:9];

    // Hidden activations and output logits
    reg signed [7:0] activation_memory [0:63];
    reg signed [31:0] logits [0:9];

    // Controller counters
    reg [3:0] group_index;
    reg [9:0] input_index;
    reg [6:0] hidden_index;
    reg [3:0] emit_index;

    // Four independent accumulators in each layer
    reg signed [31:0] acc1 [0:3];
    reg signed [31:0] acc2 [0:3];

    integer i;

    initial begin
        $readmemh("shared/mem/weights1.mem", weights1);
        $readmemh("shared/mem/biases1.mem", biases1);
        $readmemh("shared/mem/weights2.mem", weights2);
        $readmemh("shared/mem/biases2.mem", biases2);
    end

    // ==========================================
    // Four parallel first-layer weight reads
    // ==========================================

    wire signed [7:0] w1_0 =
        weights1[((group_index * 4 + 0) * 784) + input_index];

    wire signed [7:0] w1_1 =
        weights1[((group_index * 4 + 1) * 784) + input_index];

    wire signed [7:0] w1_2 =
        weights1[((group_index * 4 + 2) * 784) + input_index];

    wire signed [7:0] w1_3 =
        weights1[((group_index * 4 + 3) * 784) + input_index];

    // Four parallel signed INT8 multipliers
    wire signed [15:0] p1_0 = $signed(pixel_data) * $signed(w1_0);
    wire signed [15:0] p1_1 = $signed(pixel_data) * $signed(w1_1);
    wire signed [15:0] p1_2 = $signed(pixel_data) * $signed(w1_2);
    wire signed [15:0] p1_3 = $signed(pixel_data) * $signed(w1_3);

    // ==========================================
    // Architecture A-compatible activation scaling
    // ==========================================

    function signed [7:0] quantize_activation;
        input signed [31:0] z1;

        reg [63:0] product;
        reg [63:0] quotient;
        reg [63:0] remainder_value;

        begin
            if (z1 <= 0) begin
                quantize_activation = 8'sd0;
            end
            else begin
                product = $unsigned(z1) * 64'd417232;
                quotient = product >> 30;
                remainder_value = product & 64'h3fffffff;

                // Round to nearest, ties to even
                if (
                    remainder_value > 64'd536870912 ||
                    (
                        remainder_value == 64'd536870912 &&
                        quotient[0]
                    )
                ) begin
                    quotient = quotient + 1;
                end

                if (quotient > 127)
                    quantize_activation = 8'sd127;
                else
                    quantize_activation = quotient[7:0];
            end
        end
    endfunction

    // ==========================================
    // Four parallel second-layer weight reads
    // ==========================================

    wire signed [7:0] w2_0 =
        weights2[((group_index * 4 + 0) * 64) + hidden_index];

    wire signed [7:0] w2_1 =
        weights2[((group_index * 4 + 1) * 64) + hidden_index];

    wire signed [7:0] w2_2 =
        weights2[((group_index * 4 + 2) * 64) + hidden_index];

    wire signed [7:0] w2_3 =
        weights2[((group_index * 4 + 3) * 64) + hidden_index];

    wire signed [7:0] hidden_value =
        activation_memory[hidden_index];

    wire signed [15:0] p2_0 =
        $signed(hidden_value) * $signed(w2_0);

    wire signed [15:0] p2_1 =
        $signed(hidden_value) * $signed(w2_1);

    wire signed [15:0] p2_2 =
        $signed(hidden_value) * $signed(w2_2);

    wire signed [15:0] p2_3 =
        $signed(hidden_value) * $signed(w2_3);

    // ==========================================
    // Main controller
    // ==========================================

    always @(posedge clk or posedge rst) begin

        if (rst) begin
            state <= IDLE;

            pixel_address <= 0;
            result_valid <= 0;
            result_neuron <= 0;
            result_data <= 0;
            done <= 0;

            group_index <= 0;
            input_index <= 0;
            hidden_index <= 0;
            emit_index <= 0;

            for (i = 0; i < 4; i = i + 1) begin
                acc1[i] <= 0;
                acc2[i] <= 0;
            end

            for (i = 0; i < 64; i = i + 1)
                activation_memory[i] <= 0;

            for (i = 0; i < 10; i = i + 1)
                logits[i] <= 0;

        end
        else begin

            result_valid <= 0;

            case (state)

                // ----------------------------------
                // IDLE
                // ----------------------------------

                IDLE: begin
                    done <= 0;

                    if (start) begin
                        group_index <= 0;
                        input_index <= 0;
                        pixel_address <= 0;

                        for (i = 0; i < 4; i = i + 1)
                            acc1[i] <= 0;

                        state <= LAYER1;
                    end
                end

                // ----------------------------------
                // FIRST LAYER
                // Four neurons calculated together
                // ----------------------------------

                LAYER1: begin

                    if (input_index == 783) begin

                        activation_memory[group_index * 4 + 0]
                            <= quantize_activation(
                                acc1[0] + p1_0 +
                                biases1[group_index * 4 + 0]
                            );

                        activation_memory[group_index * 4 + 1]
                            <= quantize_activation(
                                acc1[1] + p1_1 +
                                biases1[group_index * 4 + 1]
                            );

                        activation_memory[group_index * 4 + 2]
                            <= quantize_activation(
                                acc1[2] + p1_2 +
                                biases1[group_index * 4 + 2]
                            );

                        activation_memory[group_index * 4 + 3]
                            <= quantize_activation(
                                acc1[3] + p1_3 +
                                biases1[group_index * 4 + 3]
                            );

                        for (i = 0; i < 4; i = i + 1)
                            acc1[i] <= 0;

                        if (group_index == 15) begin

                            group_index <= 0;
                            hidden_index <= 0;

                            for (i = 0; i < 4; i = i + 1)
                                acc2[i] <= 0;

                            state <= LAYER2;

                        end
                        else begin
                            group_index <= group_index + 1;
                            input_index <= 0;
                            pixel_address <= 0;
                        end

                    end
                    else begin

                        acc1[0] <= acc1[0] + p1_0;
                        acc1[1] <= acc1[1] + p1_1;
                        acc1[2] <= acc1[2] + p1_2;
                        acc1[3] <= acc1[3] + p1_3;

                        input_index <= input_index + 1;
                        pixel_address <= input_index + 1;

                    end
                end

                // ----------------------------------
                // SECOND LAYER
                // Four output neurons calculated together
                // ----------------------------------

                LAYER2: begin

                    if (hidden_index == 63) begin

                        logits[group_index * 4 + 0]
                            <= acc2[0] + p2_0 +
                               biases2[group_index * 4 + 0];

                        logits[group_index * 4 + 1]
                            <= acc2[1] + p2_1 +
                               biases2[group_index * 4 + 1];

                        logits[group_index * 4 + 2]
                            <= acc2[2] + p2_2 +
                               biases2[group_index * 4 + 2];

                        if (group_index < 2) begin
                            logits[group_index * 4 + 3]
                                <= acc2[3] + p2_3 +
                                   biases2[group_index * 4 + 3];
                        end

                        emit_index <= group_index * 4;
                        state <= EMIT;

                    end
                    else begin

                        acc2[0] <= acc2[0] + p2_0;
                        acc2[1] <= acc2[1] + p2_1;
                        acc2[2] <= acc2[2] + p2_2;
                        acc2[3] <= acc2[3] + p2_3;

                        hidden_index <= hidden_index + 1;

                    end
                end

                // ----------------------------------
                // OUTPUT LOGIT EMISSION
                // ----------------------------------

                EMIT: begin

                    result_valid <= 1;
                    result_neuron <= emit_index;
                    result_data <= logits[emit_index];

                    if (
                        emit_index == 9 ||
                        emit_index == group_index * 4 + 3
                    ) begin

                        if (group_index == 2) begin
                            state <= FINISHED;
                            done <= 1;
                        end
                        else begin
                            group_index <= group_index + 1;
                            hidden_index <= 0;

                            for (i = 0; i < 4; i = i + 1)
                                acc2[i] <= 0;

                            state <= LAYER2;
                        end

                    end
                    else begin
                        emit_index <= emit_index + 1;
                    end

                end

                // ----------------------------------
                // FINISHED
                // ----------------------------------

                FINISHED: begin
                    done <= 1;
                end

                default: state <= IDLE;

            endcase
        end
    end

endmodule
