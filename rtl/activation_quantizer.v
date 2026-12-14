
module activation_quantizer (

    input wire signed [31:0] z1,

    output reg signed [7:0] activation

);

    // Fixed-point constants
    localparam [63:0] MULTIPLIER = 64'd417232;
    localparam integer SHIFT = 30;

    reg [63:0] product;
    reg [63:0] quotient;
    reg [29:0] remainder;

    always @(*) begin

        // Default values
        product = 0;
        quotient = 0;
        remainder = 0;
        activation = 0;

        // ReLU: negative values become zero
        if (z1 > 0) begin

            // Multiply using a 64-bit intermediate
            product = $unsigned(z1) * MULTIPLIER;

            // Divide by 2^30
            quotient = product >> SHIFT;

            // Extract fractional remainder
            remainder = product[29:0];

            // Round to nearest, ties to even
            if (remainder > 30'd536870912) begin

                quotient = quotient + 1;

            end

            else if (remainder == 30'd536870912) begin

                if (quotient[0] == 1'b1)
                    quotient = quotient + 1;

            end

            // Saturate to INT8 activation range
            if (quotient > 127)
                activation = 8'sd127;

            else
                activation = quotient[7:0];

        end

    end

endmodule
