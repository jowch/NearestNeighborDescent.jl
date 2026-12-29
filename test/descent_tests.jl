
@testset "descent tests" begin
    @testset "basic usage tests" begin
        data = [rand(5) for _ in 1:20]
        k = 4
        metric = SqEuclidean()
        # vector of vectors
        @inferred nndescent(data, k, metric; max_iters=1)
        @test nndescent(data, k, metric; max_iters=1) isa HeapKNNGraph{Int, Float64}

        # matrix
        data = rand(5, 20)
        @inferred nndescent(data, k, metric; max_iters=1)
        @test nndescent(data, k, metric; max_iters=1) isa HeapKNNGraph{Int, Float64}
    end
    @testset "GraphT method tests" begin
        # test passing graph types to nndescent
        for GraphT in [HeapKNNGraph, LockHeapKNNGraph]
            data = [rand(5) for _ in 1:20]
            k = 4
            metric = Euclidean()
            @test nndescent(GraphT, data, k, metric; max_iters=1) isa GraphT
            # matrix
            data = rand(5, 20)
            @test nndescent(GraphT, data, k, metric; max_iters=1) isa GraphT
        end
        @test true
    end
    test_data = [rand(2) for _ in 1:5]
    test_metric = Euclidean()
    test_inds = Int[2 4 2 1 1;
                    5 3 4 3 4]
    test_dsts = Float64[1. 2. 3. 4. 5.;
                        2. 3. 4. 5. 6.]
    @testset "get_neighbors! tests" begin
        g = HeapKNNGraph(test_data, test_metric, test_inds, test_dsts)
        olds, news = NearestNeighborDescent.get_neighbors!(g)
        @test all(length.(olds) .== 0) # no old edges
        @test news[1] == [2, 4, 5]
        @test news[2] == [1, 3, 4]
        @test news[3] == [2, 4]
        @test news[4] == [1, 2, 3, 5]
        @test news[5] == [1, 4]
        olds, news = NearestNeighborDescent.get_neighbors!(g)
        @test all(length.(news) .== 0)
        @test olds[1] == [2, 4, 5]
        @test olds[2] == [1, 3, 4]
        @test olds[3] == [2, 4]
        @test olds[4] == [1, 2, 3, 5]
        @test olds[5] == [1, 4]
    end

    cube_points = [[0., 0., 0.],
            [0., 0., 1.],
            [0., 1., 0.],
            [0., 1., 1.],
            [1., 0., 0.],
            [1., 0., 1.],
            [1., 1., 0.],
            [1., 1., 1.]]
    cube_true_nn = transpose([2 3 5;
                         1 4 6;
                         1 4 7;
                         2 3 8;
                         1 6 7;
                         2 5 8;
                         3 5 8;
                         4 6 7])

    @testset "local_join tests" begin
        mean_knn_diameter(g) = mean([knn_diameter(g, v) for v in vertices(g)])
        Random.seed!(0)
        data = [rand(5) for _ in 1:8]
        g1 = HeapKNNGraph(data, 3, Euclidean())
        init_inds, init_dsts = knn_matrices(g1)
        g2 = LockHeapKNNGraph(data, Euclidean(), init_inds, init_dsts)
        g1_diam = mean_knn_diameter(g1)

        NearestNeighborDescent.local_join!(g1)
        NearestNeighborDescent.local_join!(g2)
        @test mean_knn_diameter(g1) ≤ g1_diam # test the knn diameter is nonincreasing
        inds1, dsts1 = knn_matrices(g1)
        inds2, dsts2 = knn_matrices(g2)
        @test all(inds1 .== inds2)
        @test all(dsts1 .== dsts2)

    end

    @testset "graph construction" begin
        function exact_knn(data, k, metric)
            n = length(data)
            return [partialsortperm([i == j ? Inf : evaluate(metric, data[i], data[j]) for j in 1:n], 1:k)
                    for i in 1:n]
        end
        recall(ids, truth) = mean(length(intersect(ids[:, i], truth[i])) / length(truth[i]) for i in eachindex(truth))

        function check_graph(graph, data, k, metric)
            ids, dists = knn_matrices(graph)
            @test size(ids) == (k, length(data))
            @test all(allunique, eachcol(ids))
            @test all(i ∉ ids[:, i] for i in axes(ids, 2))
            # edges with approximately equal weights compare as equal, so allow for those
            @test all(a <= b || a ≈ b for col in eachcol(dists) for (a, b) in zip(col, col[2:end]))
            @test all(dists[j, i] == evaluate(metric, data[i], data[ids[j, i]]) for i in axes(ids, 2), j in 1:k)
            return ids
        end

        Random.seed!(0)
        points = [randn(Float32, 10) .+ 3f0 * rand(1:5) for _ in 1:1000]
        k = 10
        # Euclidean metrics take the packed path, and the others the generic one
        @testset "$(nameof(typeof(metric)))" for metric in (Euclidean(), SqEuclidean(), Cityblock(), CosineDist())
            truth = exact_knn(points, k, metric)
            for GraphT in (HeapKNNGraph, LockHeapKNNGraph), data in (points, reduce(hcat, points))
                graph = nndescent(GraphT, data, k, metric)
                @test graph isa GraphT{Int, Float32}
                @test recall(check_graph(graph, points, k, metric), truth) > 0.95
            end
        end
        @testset "asymmetric divergence" begin
            dists = [normalize!(rand(5) .+ 0.01, 1) for _ in 1:500]
            ids = check_graph(nndescent(dists, k, KLDivergence()), dists, k, KLDivergence())
            @test recall(ids, exact_knn(dists, k, KLDivergence())) > 0.9
        end
        @testset "non-float data" begin
            strings = [rand(Bool, 40) for _ in 1:300]
            check_graph(nndescent(strings, k, Hamming()), strings, k, Hamming())
            ints = [rand(1:100, 5) for _ in 1:300]
            check_graph(nndescent(ints, k, Euclidean()), ints, k, Euclidean())
        end
        @testset "repeated points" begin
            repeated = fill([1.0, 2.0], 500)
            ids = check_graph(nndescent(repeated, k, Euclidean()), repeated, k, Euclidean())
            outlier = [repeated; [[1e6, 1e6]]]
            check_graph(nndescent(outlier, k, Euclidean()), outlier, k, Euclidean())
        end
        @testset "as many neighbors as possible" begin
            few = points[1:12]
            for metric in (Euclidean(), Cityblock())
                ids = check_graph(nndescent(few, 11, metric), few, 11, metric)
                @test all(sort(ids[:, i]) == setdiff(1:12, i) for i in 1:12)
            end
            @test_throws ErrorException nndescent(few, 12, Euclidean())
        end
        @testset "seeding and sampling" begin
            build(; kwargs...) = (Random.seed!(1); knn_matrices(nndescent(points, k, Euclidean(); kwargs...)))
            @test build() == build()
            sampled = nndescent(points, k, Euclidean(); sample_rate=0.5)
            @test recall(check_graph(sampled, points, k, Euclidean()), exact_knn(points, k, Euclidean())) > 0.9
        end
    end

end
