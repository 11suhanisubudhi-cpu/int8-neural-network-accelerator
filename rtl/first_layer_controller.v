
module first_layer_controller (
    input wire clk,
    input wire rst,
    input wire start,

    input wire signed [7:0] input_data,
    input wire signed [7:0] weight_data,
    input wire signed [31:0] bias_data,
    input wire signed [31:0] accumulator,

    output wire [9:0] input_address,
    output wire [15:0] weight_address,
    output wire [5:0] bias_address,

    output wire mac_clear,
    output wire mac_enable,

    output reg result_valid,
    output reg [5:0] result_neuron,
    output reg signed [31:0] result_data,

    output wire done
);

    // FSM states
    localparam IDLE   = 3'd0;
    localparam CLEAR  = 3'd1;
    localparam COMPUTE = 3'd2;
    localparam STORE  = 3'd3;
    localparam DONE   = 3'd4;

    reg [2:0] state;

    // Counters
    reg [5:0] neuron_index;
    reg [9:0] input_index;


    // Memory addresses
    assign input_address = input_index;

    assign weight_address =
        neuron_index * 16'd784 + input_index;

    assign bias_address = neuron_index;


    // MAC control signals
    assign mac_clear = (state == CLEAR);
    assign mac_enable = (state == COMPUTE);

    assign done = (state == DONE);


    // FSM operation
    always @(posedge clk) begin

        if (rst) begin

            state <= IDLE;

            neuron_index <= 0;
            input_index <= 0;

            result_valid <= 0;
            result_neuron <= 0;
            result_data <= 0;

        end

        else begin

            result_valid <= 0;

            case (state)

                IDLE: begin

                    if (start) begin
                        neuron_index <= 0;
                        input_index <= 0;
                        state <= CLEAR;
                    end

                end


                CLEAR: begin

                    input_index <= 0;
                    state <= COMPUTE;

                end


                COMPUTE: begin

                    if (input_index == 10'd783) begin

                        state <= STORE;

                    end

                    else begin

                        input_index <= input_index + 1'b1;

                    end

                end


                STORE: begin

                    result_data <= accumulator + bias_data;
                    result_neuron <= neuron_index;
                    result_valid <= 1;

                    if (neuron_index == 6'd63) begin

                        state <= DONE;

                    end

                    else begin

                        neuron_index <= neuron_index + 1'b1;
                        input_index <= 0;
                        state <= CLEAR;

                    end

                end


                DONE: begin

                    state <= IDLE;

                end


                default: begin

                    state <= IDLE;

                end

            endcase

        end

    end

endmodule
