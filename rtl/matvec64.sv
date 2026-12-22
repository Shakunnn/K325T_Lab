`timescale 1ns/1ps
// 64x64 signed INT8 matrix times a length-64 signed INT8 vector.
// start is sampled only while idle. w_data comes from a FIFO/BRAM, NOT raw AXI.
// Lowest byte = first input element. No bias or requantization here.
module matvec64 (
    input  logic clk, rst_n, start,
    input  logic [511:0] x_data,
    input  logic [255:0] w_data,
    input  logic w_valid,
    output logic w_ready,
    output logic signed [31:0] y_data,
    output logic [5:0] y_row,
    output logic y_valid,
    input  logic y_ready,
    output logic busy, done
);
    typedef enum logic [1:0] {IDLE, FETCH, MAC, SEND} state_t;
    state_t state;
    logic [511:0] x_buf;
    logic [255:0] w_buf;
    logic [2:0] chunk;
    logic signed [31:0] acc;
    wire [63:0] x8 = x_buf[chunk*64 +: 64];
    wire signed [31:0] p [0:7];
    for (genvar i=0; i<8; i=i+1) begin : lane
        wire signed [7:0] a = x8[8*i +: 8];
        wire signed [7:0] b = w_buf[8*i +: 8];
        wire signed [15:0] prod = a * b;
        assign p[i] = {{16{prod[15]}}, prod};
    end
    wire signed [31:0] dot8 = ((p[0]+p[1]) + (p[2]+p[3]))
                            + ((p[4]+p[5]) + (p[6]+p[7]));
    assign w_ready = (state == FETCH);
    assign y_valid = (state == SEND);
    assign busy    = (state != IDLE);

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            state <= IDLE;
            y_row <= 0;
            y_data <= 0;
            acc <= 0;
            chunk <= 0;
            done <= 0;
        end else begin
            done <= 0;
            case (state)
                IDLE: if (start) begin
                    x_buf <= x_data;
                    y_row <= 0;
                    acc <= 0;
                    chunk <= 0;
                    state <= FETCH;
                end
                FETCH: if (w_valid) begin
                    w_buf <= w_data;
                    state <= MAC;
                end
                MAC: begin
                    if (chunk == 7) begin
                        y_data <= acc + dot8;
                        state <= SEND;
                    end else begin
                        acc <= acc + dot8;
                        chunk <= chunk + 1'b1;
                        w_buf <= w_buf >> 64;
                        if (chunk == 3) state <= FETCH;
                    end
                end
                SEND: if (y_ready) begin
                    if (y_row == 63) begin
                        done <= 1;
                        state <= IDLE;
                    end else begin
                        y_row <= y_row + 1'b1;
                        chunk <= 0;
                        acc <= 0;
                        state <= FETCH;
                    end
                end
                default: state <= IDLE;
            endcase
        end
    end
endmodule
