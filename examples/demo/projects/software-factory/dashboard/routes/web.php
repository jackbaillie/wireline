<?php

use App\Http\Controllers\RunController;
use Illuminate\Support\Facades\Route;

Route::get('/runs', [RunController::class, 'index'])->middleware('auth');
Route::get('/runs/{run}', [RunController::class, 'show'])->middleware('auth');
